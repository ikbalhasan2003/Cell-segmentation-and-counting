import csv
import base64
import importlib.util
import io
import json
import os
import sqlite3
import sys
import time
import zipfile
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
from PIL import Image

root = Path.cwd()
raw = root / 'output/playwright/course-report'
scratch = Path(__file__).parent.resolve()
run = scratch / f'capture-{time.time_ns()}'
run.mkdir()
spec = importlib.util.spec_from_file_location('verification', root / 'cell_seg/outputs/ui_session8_work/verify.py')
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)
app = harness.stage_regular(run)
command = [sys.executable, '-u', str(app / 'app.py')]
sample = '02_dense_touching.png'

with harness.server(command, run, run, 'course-report', 7949, False) as url, sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=str(Path(os.environ['ProgramFiles']) / 'Google/Chrome/Application/chrome.exe'))
    page = browser.new_page(viewport={'width': 1380, 'height': 1130}, device_scale_factor=1.5, locale='en-US', accept_downloads=True)
    page.set_default_timeout(25000)
    page.goto(url)
    def button(name):
        return page.get_by_role('button', name=name, exact=True)
    def choose(selector, option):
        page.locator(selector + ' input').click()
        page.get_by_role('option', name=option, exact=True).click()
    def shot(name):
        page.evaluate('window.scrollTo(0, 0)')
        page.screenshot(path=raw / f'{name}.png', full_page=True, animations='disabled')
    choose('#image-source', 'Select an image from the samples')
    choose('#sample-image', sample)
    expect(page.get_by_text(f'Loaded {sample}.', exact=True)).to_be_visible()
    page.wait_for_function("[...document.images].some(i => i.naturalWidth === 320 && i.naturalHeight === 256)")
    shot('01-input')
    started = time.perf_counter()
    button('Segmentation Cell').click()
    expect(page.get_by_text('Preview ready · 43 cells detected.', exact=True)).to_be_visible()
    page.wait_for_function("document.querySelector('#draft-preview img')?.naturalWidth > 0")
    preview_s = time.perf_counter() - started
    shot('02-draft')
    button('Split line').click()
    canvas = page.locator('#draft-preview canvas')
    frame = page.locator('#draft-preview .image-frame')
    frame.scroll_into_view_if_needed()
    box = canvas.bounding_box()
    def point(x, y):
        return box['x'] + x * box['width'] / 320, box['y'] + y * box['height'] / 256
    page.mouse.move(*point(237, 105))
    page.mouse.down()
    page.mouse.move(*point(262, 92), steps=20)
    page.mouse.up()
    pic = canvas.evaluate("c => c.toDataURL('image/png').split(',')[1]")
    bounds = Image.open(io.BytesIO(base64.b64decode(pic))).getchannel('A').getbbox()
    print('pen bounds', bounds, 'screen', box, flush=True)
    assert bounds is not None
    shot('03-correction')
    button('Allow').click()
    try:
        expect(page.get_by_role('tab', name='Output', exact=True)).to_have_attribute('aria-selected', 'true', timeout=15000)
    except AssertionError:
        print(ascii(page.locator('body').inner_text()[-5000:]), flush=True)
        raise
    expect(page.locator('#summary .main .v')).to_have_text('44')
    page.wait_for_function("document.querySelector('#hist img')?.naturalWidth > 0")
    shot('04-output')
    with page.expect_download() as downloaded:
        page.locator('#download-zip').click()
    zip_file = downloaded.value.path().read_bytes()
    page.get_by_role('tab', name='History', exact=True).click()
    expect(page.locator('#history-table tbody tr')).to_have_count(1)
    page.wait_for_function("document.querySelector('#history-table img')?.naturalWidth > 0")
    shot('05-history')
    with page.expect_download() as downloaded:
        page.get_by_role('button', name='Download ZIP for run 1').click()
    assert downloaded.value.path().read_bytes() == zip_file
    with zipfile.ZipFile(io.BytesIO(zip_file)) as archive:
        assert archive.testzip() is None
        rows = list(csv.DictReader(archive.read('cells.csv').decode().splitlines()))
        assert len(rows) == sum(name.endswith('.png') for name in archive.namelist()) == 44
    db = (app / 'outputs/history.sqlite3').resolve()
    with sqlite3.connect(db.as_uri() + '?mode=ro', uri=True) as con:
        con.row_factory = sqlite3.Row
        record, = con.execute('SELECT * FROM runs').fetchall()
        evidence = dict(sample=sample, browser=browser.version, preview=43, corrected=44,
                        area=sum(int(row['area_px']) for row in rows), browser_preview_s=preview_s,
                        params=json.loads(record['params_json']), confirmed_at=record['confirmed_at'],
                        summary=json.loads(record['summary_json']),
                        schema=dict(con.execute("SELECT name, sql FROM sqlite_master WHERE type='table'")),
                        foreign_keys=[tuple(r) for r in con.execute('PRAGMA foreign_key_list(runs)')],
                        integrity=con.execute('PRAGMA integrity_check').fetchone()[0])
    (scratch / 'capture.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    print(json.dumps(evidence, indent=2))
    browser.close()
