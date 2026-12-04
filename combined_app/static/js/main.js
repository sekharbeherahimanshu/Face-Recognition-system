document.addEventListener('DOMContentLoaded', () => {
    // Hide loading overlay when video image loads
    const videoStream = document.getElementById('video-stream');
    const loadingOverlay = document.getElementById('video-loading');

    videoStream.onload = () => {
        loadingOverlay.style.display = 'none';
    };

    // Global properties for Chart
    Chart.defaults.color = '#94a3b8';
    Chart.defaults.font.family = "'Outfit', sans-serif";

    // Initialize Chart.js
    const ctx = document.getElementById('headcountChart').getContext('2d');
    
    // Create gradient
    const gradient = ctx.createLinearGradient(0, 0, 0, 400);
    gradient.addColorStop(0, 'rgba(0, 240, 255, 0.5)');   
    gradient.addColorStop(1, 'rgba(0, 240, 255, 0.0)');

    const headChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Head Count',
                data: [],
                borderColor: '#00f0ff',
                backgroundColor: gradient,
                borderWidth: 2,
                pointBackgroundColor: '#0f111a',
                pointBorderColor: '#00f0ff',
                pointBorderWidth: 2,
                pointRadius: 4,
                pointHoverRadius: 6,
                fill: true,
                tension: 0.4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    backgroundColor: 'rgba(15, 17, 26, 0.9)',
                    titleColor: '#fff',
                    bodyColor: '#00f0ff',
                    borderColor: 'rgba(255,255,255,0.1)',
                    borderWidth: 1,
                    padding: 10,
                    displayColors: false
                }
            },
            scales: {
                x: {
                    grid: {
                        color: 'rgba(255, 255, 255, 0.05)',
                        drawBorder: false
                    },
                    ticks: {
                        maxRotation: 0,
                        autoSkip: true,
                        maxTicksLimit: 6
                    }
                },
                y: {
                    beginAtZero: true,
                    grid: {
                        color: 'rgba(255, 255, 255, 0.05)',
                        drawBorder: false
                    },
                    ticks: {
                        stepSize: 1,
                        precision: 0
                    }
                }
            },
            animation: {
                duration: 400
            }
        }
    });

    // Populate data from API
    function fetchStats() {
        fetch('/stats')
            .then(response => response.json())
            .then(data => {
                // Update widgets
                document.getElementById('current-headcount').innerText = data.current_head_count;
                
                // Update Recognized list
                const listEl = document.getElementById('recognized-list');
                listEl.innerHTML = ''; // clear

                // De-duplicate faces for display just in case
                const uniqueFaces = [...new Set(data.current_faces)];
                document.getElementById('identified-count').innerText = uniqueFaces.length;

                if(uniqueFaces.length === 0) {
                    listEl.innerHTML = '<li class="empty-list">No known individuals detected</li>';
                } else {
                    uniqueFaces.forEach(name => {
                        const li = document.createElement('li');
                        li.innerText = name;
                        listEl.appendChild(li);
                    });
                }

                // Update Chart
                if(data.chart_labels.length > 0) {
                    headChart.data.labels = data.chart_labels;
                    headChart.data.datasets[0].data = data.chart_data;
                    headChart.update();
                }
            })
            .catch(error => {
                console.error("Error fetching stats:", error);
            });
    }

    // Poll every 1 second
    setInterval(fetchStats, 1000);
});
