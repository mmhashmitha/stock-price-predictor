document.getElementById('analyzeForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const formData = new FormData(e.target);
  const symbol = formData.get('symbol');
  const type = formData.get('type');

  try {
    const res = await fetch(`/analyze?symbol=${symbol}&type=${type}`);
    const data = await res.json();

    document.getElementById('sentimentScore').textContent = data.sentiment.toFixed(3);

    const ctx = document.getElementById('forecastChart').getContext('2d');
    new Chart(ctx, {
      type: 'line',
      data: {
        labels: data.forecast.map(d => d.date),
        datasets: [{
          label: 'Predicted Price',
          data: data.forecast.map(d => d.price),
          borderColor: 'rgb(75, 192, 192)',
          tension: 0.4
        }]
      },
      options: {
        responsive: true,
        scales: { x: { ticks: { autoSkip: true } } }
      }
    });

    const table = document.getElementById('strategyTable');
    table.innerHTML = '';
    data.strategies.forEach(row => {
      table.innerHTML += `
        <tr>
          <td>${row.date}</td>
          <td>${row.action}</td>
          <td>${row.entry?.toFixed(2) ?? '-'}</td>
          <td>${row.stop_loss?.toFixed(2) ?? '-'}</td>
          <td>${row.exit?.toFixed(2) ?? '-'}</td>
        </tr>`;
    });

    document.getElementById('results').classList.remove('hidden');
  } catch (err) {
    alert("Error fetching data. Check server or API.");
    console.error(err);
  }
});
