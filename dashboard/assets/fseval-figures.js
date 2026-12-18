/* FSEVAL dashboard: figures that fit their legend at any screen width.
   The server sizes each figure for a laptop screen. After every draw (including window resizes) this places the
   legend below the real x-axis title and sets the figure height so that the plot area keeps its size, whatever room
   the legend takes at this width: nothing overlaps or scrolls. Applies to figures whose layout.meta has "fit". */
(function () {
  'use strict';

  function fit(gd) {
    var full = gd._fullLayout;
    var spec = full && full.meta && full.meta.fit;
    var plot = gd.querySelector('.nsewdrag');
    if (!spec || !plot || !full._size || !window.Plotly) { return; }
    // the legend goes below the x-axis title (lower when Plotly rotates the tick labels on narrow screens);
    // Plotly's automatic margins then make room for it
    var title = gd.querySelector('.xtitle');
    var below = title ? Math.max(0, title.getBoundingClientRect().bottom - plot.getBoundingClientRect().bottom) + 12 : 44;
    var legendY = -below / spec.plot;
    var moveLegend = full.showlegend && Math.abs((full.legend.y || 0) - legendY) > 0.005;
    // height = toolbar + plot area + space under it: the axis title, then the legend as Plotly reserves it
    var box = gd.closest('.dash-graph') || gd.parentElement;
    var current = box.getBoundingClientRect().height;
    var legend = full.showlegend ? (full.legend._height || 0) + 12 : 0;
    var target = Math.round(spec.top + spec.plot + Math.max(full.margin.b, below + legend));
    var dh = Math.abs(target - current) >= 2 ? target - current : spec.plot - full._size.h;
    if (Math.abs(dh) < 2 && !moveLegend) { return; }
    var now = Date.now();  // safety: at most 8 adjustments within 3 s, so it can never loop
    if (!gd._fsevalSince || now - gd._fsevalSince > 3000) { gd._fsevalSince = now; gd._fsevalFits = 0; }
    if (gd._fsevalFits >= 8) { return; }
    gd._fsevalFits += 1;
    if (Math.abs(dh) >= 2) { box.style.height = Math.round(current + dh) + 'px'; }
    if (moveLegend) {
      window.Plotly.relayout(gd, {'legend.y': legendY}).then(function () { return window.Plotly.Plots.resize(gd); });
    } else {
      window.Plotly.Plots.resize(gd);
    }
  }

  function hook() {
    var graphs = document.querySelectorAll('.js-plotly-plot');
    for (var i = 0; i < graphs.length; i++) {
      var gd = graphs[i];
      if (gd._fsevalHooked || typeof gd.on !== 'function') { continue; }
      gd._fsevalHooked = true;
      gd.on('plotly_afterplot', (function (g) {
        return function () { window.requestAnimationFrame(function () { fit(g); }); };
      })(gd));
      fit(gd);
    }
  }

  setInterval(hook, 400);
})();
