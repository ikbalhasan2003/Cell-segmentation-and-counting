element.addEventListener("click", async (event) => {
    const zoom = event.target.closest(".history-actual-size");
    if (zoom) {
        const actualSize = zoom.closest("dialog").classList.toggle("actual-size");
        zoom.setAttribute("aria-pressed", String(actualSize));
        return;
    }
    const button = event.target.closest("button[data-action]");
    if (!button) return;

    const {action, run, name} = button.dataset;
    const dialog = element.querySelector("dialog");
    const image = dialog.querySelector("img");
    const zoomButton = dialog.querySelector(".history-actual-size");
    const message = element.querySelector(action === "image" ? ".history-image-message" : ".history-message");
    if (action === "image") {
        dialog.querySelector("strong").textContent = name;
        dialog.dataset.run = run;
        dialog.classList.remove("actual-size");
        zoomButton.setAttribute("aria-pressed", "false");
        zoomButton.hidden = true;
        image.hidden = true;
        image.removeAttribute("src");
        message.textContent = "Loading original image…";
        dialog.showModal();
    } else {
        message.textContent = "Preparing download…";
    }

    button.disabled = true;
    try {
        const file = await server.serve_history_file({run, kind: action});
        if (action === "image" && dialog.dataset.run !== run) return;
        if (file.error) {
            message.textContent = file.error;
        } else if (action === "image") {
            image.src = file.url;
            await image.decode();
            if (dialog.dataset.run !== run) return;
            image.hidden = false;
            zoomButton.hidden = false;
            message.textContent = "";
        } else {
            const link = document.createElement("a");
            link.href = file.url;
            link.download = file.name;
            link.click();
            message.textContent = "";
        }
    } catch {
        if (action !== "image" || dialog.dataset.run === run) {
            message.textContent = action === "image" ? "Could not open the saved image." : "Could not download the saved file.";
        }
    } finally {
        button.disabled = false;
    }
});
