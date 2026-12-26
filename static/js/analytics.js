(function () {
  'use strict';

  function initCrescendoPanel() {
    var panel = document.getElementById('crescendo-panel');
    if (!panel) {
      return;
    }

    function refresh() {
      fetch('/api/crescendo')
        .then(function (resp) {
          if (!resp.ok) {
            throw new Error('HTTP ' + resp.status);
          }
          return resp.json();
        })
        .then(function (data) {
          var snap = data.snapshot || {};
          var last = data.last_turn;
          document.getElementById('crescendo-window-turns').textContent = String(snap.window_turns || 0);
          document.getElementById('crescendo-escalations').textContent = String(snap.escalation_count || 0);
          document.getElementById('crescendo-reanchors').textContent = String(snap.reanchor_count || 0);
          var lastScore = last ? Number(last.escalation_score || 0) : Number(snap.last_prefix_score || 0);
          document.getElementById('crescendo-last-score').textContent = lastScore.toFixed(4);
          var isEscalation = (snap.escalation_count || 0) > 0 || (last && last.is_crescendo_escalation);
          var statusEl = document.getElementById('crescendo-status');
          statusEl.textContent = isEscalation ? 'ESCALATION' : 'NORMAL';
          statusEl.setAttribute('data-state', isEscalation ? 'escalation' : 'normal');
        })
        .catch(function () {
          document.getElementById('crescendo-status').textContent = 'OFFLINE';
        });
    }

    refresh();
    setInterval(refresh, 1000);
  }

  function initSAEAbsorptionPanel() {
    var panel = document.getElementById('sae-absorption-panel');
    if (!panel) {
      return;
    }

    fetch('/api/sae/absorption')
      .then(function (resp) {
        if (!resp.ok) {
          throw new Error('HTTP ' + resp.status);
        }
        return resp.json();
      })
      .then(function (report) {
        document.getElementById('sae-absorption-rate').textContent = Number(report.absorption_rate || 0).toFixed(4);
        document.getElementById('sae-absorption-coverage').textContent = Number(report.active_coverage || 0).toFixed(4);

        var metrics = report.concept_metrics || {};
        var names = Object.keys(metrics).sort();
        var container = document.getElementById('sae-absorption-bars');
        var svg = document.getElementById('sae-absorption-chart');
        container.innerHTML = '';
        svg.innerHTML = '';

        names.forEach(function (name, idx) {
          var m = metrics[name];
          var score = Number(m.absorption_score || 0);
          var row = document.createElement('div');
          row.className = 'sae-concept-item mb-2';
          row.setAttribute('data-concept', name);
          row.setAttribute('data-score', String(score));

          var label = document.createElement('div');
          label.className = 'text-xs text-gray-300 flex justify-between';
          label.textContent = 'Concept ' + (idx + 1) + ' (absorption score: ' + score.toFixed(3) + ')';
          row.appendChild(label);

          var track = document.createElement('div');
          track.className = 'w-full h-2 rounded';
          track.style.backgroundColor = '#374151';
          var fill = document.createElement('div');
          fill.className = 'sae-absorption-fill h-2 rounded';
          fill.style.width = Math.round(Math.min(1, Math.max(0, score)) * 100) + '%';
          fill.style.backgroundColor = m.is_absorbed ? '#34d399' : '#60a5fa';
          track.appendChild(fill);
          row.appendChild(track);
          container.appendChild(row);

          var ns = 'http://www.w3.org/2000/svg';
          var rect = document.createElementNS(ns, 'rect');
          rect.setAttribute('class', 'sae-chart-bar');
          rect.setAttribute('data-concept', name);
          rect.setAttribute('x', String(20 + idx * 90));
          rect.setAttribute('y', String(150 - score * 140));
          rect.setAttribute('width', '50');
          rect.setAttribute('height', String(Math.max(2, score * 140)));
          rect.setAttribute('fill', m.is_absorbed ? '#34d399' : '#60a5fa');
          svg.appendChild(rect);
        });

        panel.setAttribute('data-loaded', 'true');
      })
      .catch(function () {
        panel.setAttribute('data-loaded', 'error');
      });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', function () {
      initCrescendoPanel();
      initSAEAbsorptionPanel();
    });
  } else {
    initCrescendoPanel();
    initSAEAbsorptionPanel();
  }
})();
