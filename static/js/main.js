// Range input value updates
document.getElementById('vote_average').addEventListener('input', function() {
    document.getElementById('vote_average_value').textContent = this.value;
});

document.getElementById('imdb_rating').addEventListener('input', function() {
    document.getElementById('imdb_rating_value').textContent = this.value;
});

document.getElementById('meta_score').addEventListener('input', function() {
    document.getElementById('meta_score_value').textContent = this.value;
});

// Form submission
document.getElementById('filmForm').addEventListener('submit', async function(e) {
    e.preventDefault();
    
    const button = this.querySelector('.predict-btn');
    const btnText = button.querySelector('.btn-text');
    const btnLoader = button.querySelector('.btn-loader');
    
    // Show loader
    btnText.style.display = 'none';
    btnLoader.style.display = 'flex';
    button.disabled = true;
    
    // Collect form data
    const formData = {
        budget: parseFloat(document.getElementById('budget').value),
        popularity: parseFloat(document.getElementById('popularity').value),
        runtime: parseFloat(document.getElementById('runtime').value),
        vote_average: parseFloat(document.getElementById('vote_average').value),
        imdb_rating: parseFloat(document.getElementById('imdb_rating').value),
        meta_score: parseFloat(document.getElementById('meta_score').value),
        release_year: parseFloat(document.getElementById('release_year').value)
    };
    
    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        });
        
        const data = await response.json();
        
        if (data.success) {
            displayResults(data);
        } else {
            alert('Error: ' + data.error);
        }
    } catch (error) {
        alert('Error: ' + error.message);
    } finally {
        // Hide loader
        btnText.style.display = 'inline';
        btnLoader.style.display = 'none';
        button.disabled = false;
    }
});

function displayResults(data) {
    const resultsCard = document.getElementById('resultsCard');
    
    // Format currency helper
    const formatCurrency = (value) => {
        if (value >= 1_000_000_000) {
            return '$' + (value / 1_000_000_000).toFixed(2) + 'B';
        } else if (value >= 1_000_000) {
            return '$' + (value / 1_000_000).toFixed(2) + 'M';
        } else if (value >= 1_000) {
            return '$' + (value / 1_000).toFixed(2) + 'K';
        } else {
            return '$' + value.toFixed(0);
        }
    };
    
    // Update ROI with range
    document.getElementById('roiValue').textContent = data.roi + 'x';
    document.getElementById('roiRange').textContent = 
        `Range: ${data.roi_low}x – ${data.roi_high}x`;
    
    // Update scenario forecasts
    document.getElementById('conservativeROI').textContent = data.conservative_roi + 'x';
    document.getElementById('conservativeRev').textContent = formatCurrency(data.conservative_revenue);
    
    document.getElementById('expectedROI').textContent = data.expected_roi + 'x';
    document.getElementById('expectedRev').textContent = formatCurrency(data.expected_revenue);
    
    document.getElementById('optimisticROI').textContent = data.optimistic_roi + 'x';
    document.getElementById('optimisticRev').textContent = formatCurrency(data.optimistic_revenue);
    
    // Update financial metrics
    document.getElementById('revenueValue').textContent = formatCurrency(data.predicted_revenue);
    document.getElementById('revenueRange').textContent = 
        `${formatCurrency(data.revenue_low)} – ${formatCurrency(data.revenue_high)}`;
    
    document.getElementById('profitValue').textContent = formatCurrency(data.profit);
    document.getElementById('breakEven').textContent = formatCurrency(data.break_even);
    
    // Update break-even probability with color
    const breakEvenProb = document.getElementById('breakEvenProb');
    breakEvenProb.textContent = data.break_even_probability;
    breakEvenProb.style.color = data.break_even_color;
    
    // Update performance tier badge
    const successBadge = document.getElementById('successBadge');
    document.getElementById('successCategory').textContent = data.performance_tier;
    successBadge.style.backgroundColor = data.performance_color;
    successBadge.style.color = 'white';
    
    // Update risk badge with score
    const riskBadge = document.getElementById('riskBadge');
    document.getElementById('riskLabel').textContent = `${data.risk_level} (${data.risk_score}/100)`;
    riskBadge.style.backgroundColor = data.risk_color;
    riskBadge.style.color = 'white';
    
    // Update strategy
    document.getElementById('strategy').textContent = data.strategy;
    document.getElementById('strategyDesc').textContent = data.strategy_desc;
    document.getElementById('cluster').textContent = data.cluster;
    
    // Show results with animation
    resultsCard.style.opacity = '0';
    resultsCard.style.transform = 'translateY(20px)';
    
    setTimeout(() => {
        resultsCard.style.transition = 'all 0.5s ease';
        resultsCard.style.opacity = '1';
        resultsCard.style.transform = 'translateY(0)';
    }, 100);
    
    // Scroll to results on mobile
    if (window.innerWidth <= 968) {
        resultsCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
}
