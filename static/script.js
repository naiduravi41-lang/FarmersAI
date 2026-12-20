
const imageInput = document.getElementById("imageInput");
const uploadArea = document.getElementById("uploadArea");
const chooseBtn = document.getElementById("chooseBtn");
const preview = document.getElementById("preview");
const predictBtn = document.getElementById("predictBtn");

const result = document.getElementById("result");
const loading = document.getElementById("loading");
const error = document.getElementById("error");

let selectedFile = null;

chooseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    imageInput.click();
});

uploadArea.addEventListener("click", () => imageInput.click());

imageInput.addEventListener("change", (e) => {
    handleFile(e.target.files[0]);
});

function handleFile(file) {
    if (!file) return;

    if (!file.type.startsWith("image/")) {
        showError("Please select a valid image.");
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        showError("Image must be smaller than 10 MB.");
        return;
    }

    selectedFile = file;

    const reader = new FileReader();

    reader.onload = (e) => {
        preview.src = e.target.result;
        preview.style.display = "block";
        document.getElementById("uploadContent").style.display = "none";
    };

    reader.readAsDataURL(file);

    predictBtn.disabled = false;
    result.hidden = true;
    error.hidden = true;
}

function showError(message) {
    error.textContent = message;
    error.hidden = false;
}

uploadArea.addEventListener("dragover", (e) => {
    e.preventDefault();
});

uploadArea.addEventListener("drop", (e) => {
    e.preventDefault();
    handleFile(e.dataTransfer.files[0]);
});

predictBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    const formData = new FormData();
    formData.append("image", selectedFile);

    loading.hidden = false;
    result.hidden = true;
    error.hidden = true;
    predictBtn.disabled = true;

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        document.getElementById("resultTitle").textContent =
            data.status;

        document.getElementById("resultConfidence").textContent =
            "Model confidence: " + data.confidence + "%";

        document.getElementById("resultAdvice").textContent =
            data.advice;

        result.hidden = false;

    } catch (err) {
        showError(err.message);
    } finally {
        loading.hidden = true;
        predictBtn.disabled = !selectedFile;
    }
});
