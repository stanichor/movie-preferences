// Keep the disclosure and scroll region stable when the plot is redrawn.
// Build rows only on demand. Simulation histories can append to the same series.
window.chartData = (() => {
  const panels = new WeakMap();

  function table(anchor, caption, headers, rows, history = null) {
    let panel = panels.get(anchor);
    if (!panel) {
      const details = document.createElement('details');
      details.className = 'chart-data';
      const summary = document.createElement('summary');
      summary.textContent = 'View data';
      const region = document.createElement('div');
      region.tabIndex = 0;
      region.setAttribute('role', 'region');
      const grid = document.createElement('table');
      region.append(grid);
      details.append(summary, region);
      anchor.after(details);
      panel = { details, summary, region, grid };
      panels.set(anchor, panel);
      details.addEventListener('toggle', () => {
        if (details.open) panel.render();
      });
    }
    const { details, summary, region, grid } = panel;
    summary.setAttribute('aria-label', 'View data for ' + caption);
    region.setAttribute('aria-label', caption);
    panel.render = () => {
      if (!history || history !== panel.history) {
        grid.replaceChildren();
        grid.createCaption().textContent = caption;
        const head = grid.createTHead().insertRow();
        for (const label of headers) {
          const th = document.createElement('th');
          th.scope = 'col';
          th.textContent = label;
          head.append(th);
        }
        grid.createTBody();
        panel.history = history;
      }
      const body = grid.tBodies[0];
      const valuesToAdd = rows(body.rows.length);
      if (!valuesToAdd.length && !body.rows.length) {
        const cell = body.insertRow().insertCell();
        cell.colSpan = headers.length;
        cell.textContent = 'No data for this selection.';
      }
      for (const values of valuesToAdd) {
        const row = body.insertRow();
        for (const value of values) row.insertCell().textContent = value ?? '—';
      }
    };
    if (details.open) panel.render();
  }

  function histogram(anchor, caption, counts, edges, unit) {
    const range = i => edges[i] + ' to ' + edges[i + 1] + unit;
    table(anchor, caption, ['Range', 'Participants'], () => counts.map((n, i) => [range(i), n]));
    const peak = Math.max(...counts);
    const total = counts.reduce((a, b) => a + b, 0);
    const quartile = fraction => {
      let sum = 0;
      return counts.findIndex(n => (sum += n) >= total * fraction);
    };
    return 'Most populated range: ' + counts.flatMap((n, i) => n === peak ? [range(i)] : []).join(' and ') +
      ' (' + peak + ' participants). The middle half falls within ' +
      edges[quartile(.25)] + ' to ' + edges[quartile(.75) + 1] + unit + '.';
  }

  function clear(anchor) {
    panels.get(anchor)?.details.remove();
    panels.delete(anchor);
  }

  return { table, histogram, clear };
})();
