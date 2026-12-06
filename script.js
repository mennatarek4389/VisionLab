const imageInput = document.getElementById("imageInput");
const uploadBtn = document.getElementById("uploadBtn");
const uploadStatus = document.getElementById("uploadStatus");
const preview = document.getElementById("preview");

let imageUploaded = false;

uploadBtn.addEventListener("click", async () => {
    const file = imageInput.files[0];

    if (!file) {
        alert("Please select an image first.");
        return;
    }

    const formData = new FormData();
    formData.append("image", file);

    uploadBtn.disabled = true;
    uploadStatus.textContent = "Uploading...";

    try {
        const response = await fetch("/api/upload", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) throw new Error(data.error);

        imageUploaded = true;
        preview.src = data.image;
        preview.style.display = "block";
        uploadStatus.textContent = "Image uploaded successfully!";
    } catch (error) {
        uploadStatus.textContent = error.message;
    } finally {
        uploadBtn.disabled = false;
    }
});

async function runAction(action) {
    if (!imageUploaded) {
        alert("Please upload an image first.");
        return;
    }
    
 const section = [
    "original",
    "crop",
    "resize",
    "rescale",
    "quantize"
].includes(action)
    ? "results4"
    : ["dctCompress", "compress7"].includes(action)
    ? "results5"
    : ["cmy", "cmyk", "hsv"].includes(action)
    ? "results6"
    : "results6";

    const container = document.getElementById(section);

    container.innerHTML = "<p>Processing image...</p>";

    try {
        const response = await fetch("/api/run", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ action })
        });

        const data = await response.json();

        if (!response.ok) throw new Error(data.error);

        container.innerHTML = "";

        if (data.results) {
            data.results.forEach(item => {
                const card = document.createElement("div");
                card.className = "result-card";

                const title = document.createElement("h3");
                title.textContent = item.title;
                card.appendChild(title);

                if (item.image) {
                    const img = document.createElement("img");
                    img.src = item.image;
                    img.alt = item.title;
                    card.appendChild(img);
                }

                if (item.text) {
                    const p = document.createElement("p");
                    p.textContent = item.text;
                    card.appendChild(p);
                }

                container.appendChild(card);
            });
        }

        if (data.message) {
            const message = document.createElement("p");
            message.textContent = data.message;
            container.prepend(message);
        }

    } catch (error) {
        container.textContent = "Error: " + error.message;
    }
}

document.querySelectorAll("[data-action]").forEach(button => {
    button.addEventListener("click", () => {
        runAction(button.dataset.action);
    });
});

