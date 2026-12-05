const frame = element.querySelector(".image-frame");
const stage = frame.querySelector(".pen-stage");
const image = stage.querySelector("img");
const canvas = stage.querySelector("canvas");
const context = canvas.getContext("2d");
const pen = element.querySelector("[data-action=pen]");
const split = element.querySelector("[data-action=split]");
const undo = element.querySelector("[data-action=undo]");
const clear = element.querySelector("[data-action=clear]");
const strokes = [];
let revision;
let zoom = 0;
let gesture;
let tool;

function resize() {
    if (!revision || !frame.clientWidth) return;
    const fit = Math.min(frame.clientWidth / canvas.width, frame.offsetHeight / canvas.height);
    const scale = fit * 1.3 ** zoom;
    stage.style.width = `${canvas.width * scale}px`;
    stage.style.height = `${canvas.height * scale}px`;
}

function updateTools() {
    pen.setAttribute("aria-pressed", tool === "pen");
    split.setAttribute("aria-pressed", tool === "split");
    frame.classList.toggle("drawing", Boolean(tool));
    undo.disabled = clear.disabled = strokes.length === 0;
}

function draw(context, from, to) {
    context.strokeStyle = context.fillStyle = "#ff00c8";
    context.lineWidth = 3;
    context.lineCap = "round";
    context.beginPath();
    if (from === to) {
        context.arc(from.x, from.y, 1.5, 0, Math.PI * 2);
        context.fill();
    } else {
        context.moveTo(from.x, from.y);
        context.lineTo(to.x, to.y);
        context.stroke();
    }
}

function repaint() {
    context.clearRect(0, 0, canvas.width, canvas.height);
    for (const {points} of strokes) paintLine(context, points);
    updateTools();
}

function paintLine(context, points) {
    points.forEach((point, index) => draw(context, points[Math.max(0, index - 1)], point));
}

canvas.readPenMarks = () => {
    if (!strokes.length) return "";
    const layer = document.createElement("canvas");
    layer.width = canvas.width;
    layer.height = canvas.height;
    const mask = layer.getContext("2d");

    function encode(kind) {
        const marks = strokes.filter(stroke => stroke.tool === kind);
        if (!marks.length) return null;
        mask.clearRect(0, 0, layer.width, layer.height);
        for (const {points} of marks) {
            if (kind === "split") {
                paintLine(mask, points);
            } else {
                mask.beginPath();
                mask.moveTo(points[0].x, points[0].y);
                for (const point of points.slice(1)) mask.lineTo(point.x, point.y);
                mask.closePath();
                mask.fill();
            }
        }
        return layer.toDataURL("image/png");
    }

    return JSON.stringify([revision, encode("split"), encode("pen")]);
};

function displayPreview() {
    const preview = props.value ? JSON.parse(props.value) : null;
    if (!preview || revision !== preview.revision) {
        revision = preview?.revision;
        canvas.dataset.revision = revision || "";
        canvas.width = preview?.width || 1;
        canvas.height = preview?.height || 1;
        zoom = 0;
        gesture = undefined;
        tool = undefined;
        strokes.length = 0;
        frame.scrollTo(0, 0);
        updateTools();
    }
    if (preview) {
        image.src = preview.url;
        resize();
    } else {
        image.removeAttribute("src");
    }
}

function pointAt(event) {
    const rect = canvas.getBoundingClientRect();
    return {
        x: Math.max(0, Math.min(canvas.width - 0.5,
            (event.clientX - rect.left) * canvas.width / rect.width)),
        y: Math.max(0, Math.min(canvas.height - 0.5,
            (event.clientY - rect.top) * canvas.height / rect.height)),
    };
}

canvas.addEventListener("pointerdown", (event) => {
    if (!revision || gesture || event.button !== 0) return;
    if (!tool && event.pointerType !== "mouse") return;
    event.preventDefault();
    canvas.setPointerCapture(event.pointerId);
    gesture = {id: event.pointerId, x: event.clientX, y: event.clientY,
        left: frame.scrollLeft, top: frame.scrollTop};
    if (tool) {
        const point = pointAt(event);
        gesture.stroke = {tool, points: [point]};
        strokes.push(gesture.stroke);
        draw(context, point, point);
        updateTools();
    }
});

canvas.addEventListener("pointermove", (event) => {
    if (gesture?.id !== event.pointerId) return;
    if (gesture.stroke) {
        const point = pointAt(event);
        const points = gesture.stroke.points;
        draw(context, points.at(-1), point);
        points.push(point);
    } else {
        frame.scrollTo(gesture.left + gesture.x - event.clientX,
            gesture.top + gesture.y - event.clientY);
    }
});

for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
    canvas.addEventListener(name, (event) => {
        if (gesture?.id !== event.pointerId) return;
        if (gesture.stroke?.tool === "pen") {
            const {points} = gesture.stroke;
            draw(context, points.at(-1), points[0]);
            points.push(points[0]);
        }
        gesture = undefined;
    });
}

element.addEventListener("click", (event) => {
    if (!revision || gesture) return;
    const action = event.target.closest("[data-action]")?.dataset.action;
    switch (action) {
        case "pen":
        case "split":
            tool = tool === action ? undefined : action;
            updateTools();
            break;
        case "undo":
            strokes.pop();
            repaint();
            break;
        case "clear":
            strokes.length = 0;
            repaint();
            break;
        case "zoom-in":
            zoom = Math.min(7, zoom + 1);
            resize();
            break;
        case "zoom-out":
            zoom = Math.max(-3, zoom - 1);
            resize();
            break;
        case "fit":
            zoom = 0;
            resize();
            frame.scrollTo(0, 0);
            break;
    }
});

new ResizeObserver(resize).observe(frame);
watch("value", displayPreview);
displayPreview();
