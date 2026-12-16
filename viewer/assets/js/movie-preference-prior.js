(() => {
  const root = document.querySelector('[data-preference-prior]');
  if (!root) return;

  const select = root.querySelector('[data-role="dimension-select"]');
  const previous = root.querySelector('[data-role="previous"]');
  const next = root.querySelector('[data-role="next"]');
  const counter = root.querySelector('[data-role="counter"]');
  const title = root.querySelector('[data-role="title"]');
  const chart = root.querySelector('[data-role="chart"]');
  const mean = root.querySelector('[data-role="mean"]');
  const sd = root.querySelector('[data-role="sd"]');
  const positive = root.querySelector('[data-role="positive"]');
  const range = root.querySelector('[data-role="range"]');
  const relatedPositive = root.querySelector('[data-role="related-positive"]');
  const relatedNegative = root.querySelector('[data-role="related-negative"]');
  const content = root.querySelector('[data-role="content"]');
  const status = root.querySelector('[data-role="status"]');
  const svgNamespace = 'http://www.w3.org/2000/svg';
  const syncEvent = root.dataset.syncEvent || 'stanichor:movie-dimension-selected';
  const selectionKey = root.dataset.selectionKey || 'movieDimensionSelection';
  const displayDigits = Number(root.dataset.displayDigits || 3);
  let chartAxis = { lower: -.8, upper: .8,
    ticks: Array.from({ length: 9 }, (_, index) => (index - 4) / 5) };

  function signed(value, digits = displayDigits) {
    const places = digits === 2 ? 2 : Math.abs(value) < .0005 ? 4 : digits;
    const signValue = digits === 2 ? Number(value.toFixed(2)) : value;
    return `${signValue < 0 ? '−' : '+'}${Math.abs(value).toFixed(places)}`;
  }

  function svgElement(type, attributes) {
    const element = document.createElementNS(svgNamespace, type);
    Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, String(value)));
    return element;
  }

  function drawChart(dimension) {
    const width = 720;
    const leftMargin = 51;
    const rightMargin = 24;
    const baseline = 181;
    const height = 147;
    const mu = dimension.mean;
    const sigma = dimension.sd;
    // Keep coefficients comparable while giving each density curve room to breathe.
    let { lower, upper, ticks } = chartAxis;
    let tickDecimals = 1;
    if (root.dataset.axisMode === 'adaptive') {
      const extentLower = Math.min(0, mu - 3 * sigma);
      const extentUpper = Math.max(0, mu + 3 * sigma);
      const padding = (extentUpper - extentLower) * .06;
      const targetStep = (extentUpper - extentLower + 2 * padding) / 9;
      const stepMagnitude = 10 ** Math.floor(Math.log10(targetStep));
      const step = [1, 2, 5, 10].map((value) => value * stepMagnitude)
        .find((value) => value >= targetStep);
      lower = Math.floor((extentLower - padding) / step) * step;
      upper = Math.ceil((extentUpper + padding) / step) * step;
      ticks = Array.from({ length: Math.round((upper - lower) / step) + 1 },
        (_, index) => lower + index * step);
      tickDecimals = Math.max(1, -Math.floor(Math.log10(step)));
    }
    const peakDensity = 1 / (sigma * Math.sqrt(2 * Math.PI));
    const roughStep = peakDensity * 1.15 / 4;
    const magnitude = 10 ** Math.floor(Math.log10(roughStep));
    const densityStep = [1, 2, 5, 10].map((value) => value * magnitude)
      .find((value) => value >= roughStep);
    const densityMaximum = Math.ceil(peakDensity * 1.15 / densityStep) * densityStep;

    const x = (value) => leftMargin + (value - lower) / (upper - lower)
      * (width - leftMargin - rightMargin);
    const y = (value) => baseline - height / densityMaximum
      * Math.exp(-.5 * ((value - mu) / sigma) ** 2) / (sigma * Math.sqrt(2 * Math.PI));
    const curve = (start, end, count) => Array.from({ length: count + 1 }, (_, index) => {
      const value = start + (end - start) * index / count;
      return `${index ? 'L' : 'M'}${x(value).toFixed(2)},${y(value).toFixed(2)}`;
    }).join(' ');

    const parts = [];
    const densityDecimals = Math.max(0, -Math.floor(Math.log10(densityStep)));
    const densityTicks = Math.round(densityMaximum / densityStep);
    for (let tick = 0; tick <= densityTicks; tick++) {
      const value = tick * densityStep;
      const position = baseline - height * value / densityMaximum;
      parts.push(svgElement('line', {
        class: 'preference-prior-grid',
        x1: leftMargin, x2: width - rightMargin, y1: position, y2: position,
        'stroke-width': 1,
      }));
      const label = svgElement('text', {
        class: 'preference-prior-tick-label',
        x: leftMargin - 10, y: position + 4, 'text-anchor': 'end',
        'font-size': 11, 'font-family': 'sans-serif',
      });
      label.textContent = tick === 0 ? '0' : value.toFixed(densityDecimals);
      parts.push(label);
    }
    for (const value of ticks) {
      const position = x(value);
      parts.push(svgElement('line', {
        class: 'preference-prior-grid',
        x1: position, x2: position, y1: 22, y2: baseline,
        'stroke-width': 1,
      }));
      parts.push(svgElement('line', {
        class: 'preference-prior-axis',
        x1: position, x2: position, y1: baseline, y2: baseline + 5,
        'stroke-width': 1,
      }));
      const label = svgElement('text', {
        class: 'preference-prior-tick-label',
        x: position, y: baseline + 22, 'text-anchor': 'middle',
        'font-size': 12, 'font-family': 'sans-serif',
      });
      label.textContent = value.toFixed(tickDecimals).replace('-', '−');
      parts.push(label);
    }
    const densityLabel = svgElement('text', {
      class: 'preference-prior-tick-label',
      x: leftMargin, y: 20,
      'font-size': 11, 'font-family': 'sans-serif',
    });
    densityLabel.textContent = 'Density';
    parts.push(densityLabel);

    const [low90, high90] = dimension.range_90;
    parts.push(svgElement('path', {
      class: 'preference-prior-range',
      d: `M${x(low90).toFixed(2)},${baseline} ${curve(low90, high90, 100).replace(/^M/, 'L')} L${x(high90).toFixed(2)},${baseline} Z`,
    }));
    parts.push(svgElement('line', {
      class: 'preference-prior-zero',
      x1: x(0), x2: x(0), y1: 20, y2: baseline,
      'stroke-width': 1.35, 'stroke-dasharray': '5 5',
    }));
    parts.push(svgElement('path', {
      class: 'preference-prior-curve',
      d: curve(lower, upper, 220), fill: 'none',
      'stroke-width': 2.5, 'stroke-linejoin': 'round',
    }));
    parts.push(svgElement('line', {
      class: 'preference-prior-mean',
      x1: x(mu), x2: x(mu), y1: y(mu), y2: baseline,
      'stroke-width': 1.3,
    }));
    parts.push(svgElement('circle', {
      class: 'preference-prior-mean-point',
      cx: x(mu), cy: y(mu), r: 3.7,
    }));
    parts.push(svgElement('line', {
      class: 'preference-prior-axis',
      x1: leftMargin, x2: width - rightMargin, y1: baseline, y2: baseline,
      'stroke-width': 1,
    }));
    const axisLabel = svgElement('text', {
      class: 'preference-prior-axis-label',
      x: width / 2, y: 228, 'text-anchor': 'middle',
      'font-size': 12, 'font-family': 'sans-serif',
    });
    axisLabel.textContent = 'Preference coefficient';
    parts.push(axisLabel);
    chart.replaceChildren(...parts);
    chart.setAttribute('aria-label',
      `Gaussian preference coefficient distribution for ${dimension.name}; `
      + `mean ${signed(mu)}, standard deviation ${sigma.toFixed(displayDigits)}, `
      + `middle 90 percent from ${signed(low90)} to ${signed(high90)}.`);
  }

  fetch(root.dataset.src)
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    })
    .then((prior) => {
      const dimensions = prior.dimensions;
      if (!Array.isArray(dimensions) || dimensions.length === 0
        || dimensions.some((dimension, index) =>
          dimension.number !== index + 1 || !Number.isFinite(dimension.mean)
          || !Number.isFinite(dimension.sd)
          || dimension.sd <= 0)) {
        throw new Error('Invalid preference dimensions');
      }
      if (Number.isFinite(prior.axis_min) && Number.isFinite(prior.axis_max)
        && prior.axis_min < prior.axis_max && Array.isArray(prior.axis_ticks)
        && prior.axis_ticks.every((tick) => Number.isFinite(tick)
          && tick >= prior.axis_min && tick <= prior.axis_max)) {
        chartAxis = { lower: prior.axis_min, upper: prior.axis_max,
          ticks: prior.axis_ticks };
      }

      select.replaceChildren(...dimensions.map((dimension, index) => {
        const option = document.createElement('option');
        option.value = String(index);
        option.textContent = `${dimension.name} · ${String(dimension.number).padStart(3, '0')}`;
        return option;
      }));

      chartData.table(root.querySelector('.preference-prior-units'), 'Preference coefficients across users',
        ['Dimension', 'Mean', 'SD', 'Positive', 'Middle 90%'],
        () => dimensions.map(d => [d.name, signed(d.mean), d.sd.toFixed(displayDigits),
          (100 * d.positive_probability).toFixed(1) + '%', d.range_90.map(v => signed(v)).join(' to ')]));

      function relatedButton(item) {
        const button = document.createElement('button');
        button.type = 'button';
        button.setAttribute('aria-label', `Explore ${item.name}, correlation ${signed(item.r, 2)}`);
        const name = document.createElement('span');
        name.textContent = item.name;
        const correlation = document.createElement('span');
        correlation.className = 'preference-prior-related-r';
        correlation.textContent = signed(item.r, 2);
        button.append(name, correlation);
        button.addEventListener('click', () => {
          show(item.number - 1);
          select.focus();
        });
        return button;
      }

      function show(index, notify = true) {
        const dimension = dimensions[index];
        select.value = String(index);
        counter.textContent = `${dimension.number} / ${dimensions.length}`;
        title.textContent = dimension.name;
        mean.textContent = signed(dimension.mean);
        sd.textContent = dimension.sd.toFixed(displayDigits);
        positive.textContent = `${(dimension.positive_probability * 100).toFixed(0)}%`;
        range.textContent = `${signed(dimension.range_90[0])} to ${signed(dimension.range_90[1])}`;
        drawChart(dimension);
        relatedPositive.replaceChildren(...dimension.related_positive.map(relatedButton));
        relatedNegative.replaceChildren(...dimension.related_negative.map(relatedButton));
        previous.disabled = index === 0;
        next.disabled = index === dimensions.length - 1;
        status.textContent = chart.getAttribute('aria-label');
        if (notify) {
          document[selectionKey] = index;
          document.dispatchEvent(new CustomEvent(syncEvent, {
            detail: { index, source: 'preference-prior' },
          }));
        }
      }

      select.disabled = false;
      content.hidden = false;
      select.addEventListener('change', () => show(Number(select.value)));
      previous.addEventListener('click', () => show(Number(select.value) - 1));
      next.addEventListener('click', () => show(Number(select.value) + 1));
      document.addEventListener(syncEvent, (event) => {
        const index = event.detail.index;
        if (event.detail.source !== 'preference-prior'
          && Number.isInteger(index) && index >= 0 && index < dimensions.length) {
          show(index, false);
        }
      });
      const initial = document[selectionKey];
      show(Number.isInteger(initial) && initial >= 0 && initial < dimensions.length ? initial : 0, false);
    })
    .catch(() => {
      select.replaceChildren(new Option('Unable to load preference prior'));
      status.textContent = 'The preference-prior explorer could not be loaded.';
    });
})();
