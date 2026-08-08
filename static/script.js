// Update range outputs when sliders change
document.getElementById('sepal_length').addEventListener('input', (e) => {
    document.getElementById('sepal_length_output').textContent = e.target.value;
});

document.getElementById('sepal_width').addEventListener('input', (e) => {
    document.getElementById('sepal_width_output').textContent = e.target.value;
});

document.getElementById('petal_length').addEventListener('input', (e) => {
    document.getElementById('petal_length_output').textContent = e.target.value;
});

document.getElementById('petal_width').addEventListener('input', (e) => {
    document.getElementById('petal_width_output').textContent = e.target.value;
});

// Send prediction request
async function predict() {
    const data = {
        sepal_length: document.getElementById('sepal_length').value,
        sepal_width: document.getElementById('sepal_width').value,
        petal_length: document.getElementById('petal_length').value,
        petal_width: document.getElementById('petal_width').value
    };

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });

        const result = await response.json();
        displayResult(result);
    } catch (error) {
        console.error('Error:', error);
        alert('Error making prediction');
    }
}

// Display prediction results
function displayResult(result) {
    // Show species
    document.getElementById('species').textContent = result.species.toUpperCase();

    // Build confidence chart
    const chartDiv = document.getElementById('chart');
    chartDiv.innerHTML = '';

    const maxConfidence = Math.max(...Object.values(result.probabilities));

    for (const [species, confidence] of Object.entries(result.probabilities)) {
        const percentage = (confidence * 100).toFixed(1);
        const width = (confidence / maxConfidence) * 100;

        const barHTML = `
            <div class="confidence-bar">
                <div class="confidence-label">
                    <span>${species.toUpperCase()}</span>
                    <span>${percentage}%</span>
                </div>
                <div class="confidence-fill" style="width: 0%"></div>
            </div>
        `;

        chartDiv.innerHTML += barHTML;

        // Animate bar fill
        setTimeout(() => {
            const fills = chartDiv.querySelectorAll('.confidence-fill');
            fills[fills.length - 1].style.width = width + '%';
        }, 100);
    }

    // Show results
    document.getElementById('result').style.display = 'block';
}
