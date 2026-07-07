const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const result = document.getElementById("result");
const status = document.getElementById("status");
const hint = document.getElementById("hint");
const context = canvas.getContext("2d");
let cameraReady = false;

const apiBaseUrl = window.location.port === "5000"
    ? ""
    : "http://127.0.0.1:5000";

navigator.mediaDevices.getUserMedia({ video: true })
    .then(stream => {
        video.srcObject = stream;
        video.addEventListener("loadedmetadata", () => {
            canvas.width = video.videoWidth || 640;
            canvas.height = video.videoHeight || 480;
            cameraReady = true;
            status.innerText = "Camera ready";
            hint.innerText = "Keep your face centered while the model reads your expression.";
        });
    })
    .catch(error => {
        result.innerText = "Camera blocked";
        status.innerText = "Camera unavailable";
        hint.innerText = "Allow camera access in your browser and reload the page.";
        result.classList.add("error");
    });

async function detectEmotion() {
    if (!cameraReady) {
        return;
    }

    try {
        context.drawImage(video, 0, 0, canvas.width, canvas.height);

        const imageData = canvas.toDataURL("image/jpeg");

        const response = await fetch(`${apiBaseUrl}/predict`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ image: imageData })
        });

        const data = await response.json();

        if (!response.ok) {
            result.innerText = "Prediction error";
            status.innerText = "Server issue";
            hint.innerText = data.error || "The server could not process this frame.";
            result.classList.add("error");
            return;
        }

        if (data.emotion === "No face detected") {
            result.innerText = "No face";
            status.innerText = "Searching";
            hint.innerText = "Move closer, face the camera, or improve the lighting.";
            result.classList.remove("error");
        } else {
            result.innerText = data.emotion;
            status.innerText = "Face detected";
            hint.innerText = "Emotion updated live from the webcam feed.";
            result.classList.remove("error");
        }
    } catch (error) {
        result.innerText = "Offline";
        status.innerText = "Server offline";
        hint.innerText = "Start the Flask server, then refresh this page.";
        result.classList.add("error");
    }
}

setInterval(detectEmotion, 1000);
