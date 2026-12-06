---
layout: default
permalink: /repositories/
title: repositories
description: Open-source projects, research implementations, and experiments on GitHub.
nav: true
nav_order: 4
---

<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;1,400&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">

{% assign gh_users = site.data.repositories.github_users %}
{% assign gh_repos = site.data.repositories.github_repos %}

<div class="bp-page">
  <!-- 1. FULL-BLEED DARK COMMAND DECK HERO -->
  <section class="cd-hero bp-bleed">
    <div class="cd-hero-glow" aria-hidden="true"></div>
    <div class="bp-inner">
      <div class="cd-hero-top">
        <div>
          <div class="cd-status-line">
            <span class="cd-live-dot"></span>
            GITHUB // {{ gh_users[0] | upcase }} &middot; {{ gh_repos | size }} PINNED REPOSITORIES
          </div>
          <h1 class="cd-title">Repositories</h1>
          <p class="cd-lead">
            Open-source codebases, research implementations, medical imaging benchmarks, and MLOps pipelines.
          </p>
        </div>

        {% if gh_users and gh_users.size > 0 %}
          <a
            href="https://github.com/{{ gh_users[0] }}"
            target="_blank"
            rel="noopener noreferrer"
            class="cd-gh-btn"
          >
            <i class="fa-brands fa-github"></i> github.com/{{ gh_users[0] }} <span>&#8599;</span>
          </a>
        {% endif %}
      </div>

      <!-- Split Telemetry Panel -->
      <div class="cd-telemetry">
        <div class="cd-stats-panel">
          {% if gh_users %}
            {% for user in gh_users %}
              {% include repository/repo_user.liquid username=user %}
            {% endfor %}
          {% endif %}
        </div>

        <div class="cd-focus-panel">
          <span class="cd-panel-label">CORE STACK &amp; DOMAINS</span>
          <div class="cd-tag-cloud">
            <span>PyTorch</span>
            <span>Computer Vision</span>
            <span>LLMs &amp; VLMs</span>
            <span>Medical Imaging</span>
            <span>MLOps</span>
            <span>Docker &amp; K8s</span>
            <span>Data Visualization</span>
          </div>
          <label class="cd-cmd-search" aria-label="Filter repositories">
            <span class="cd-prompt">$</span>
            <input type="search" id="cd-repo-search" placeholder="filter --repo name..." autocomplete="off">
          </label>
        </div>
      </div>
    </div>
  </section>

  <!-- 2. NUMBERED REPOSITORY DECK GRID -->
  {% if gh_repos %}
    <section class="cd-deck-section">
      <div class="cd-deck-bar">
        <span class="bp-kicker">PINNED INDEX &middot; <span id="cd-shown-count">{{ gh_repos | size }}</span> OF {{ gh_repos | size }}</span>
      </div>

      <div class="cd-repo-grid" id="cd-repo-grid">
        {% for repo in gh_repos %}
          {% assign repo_short = repo | split: '/' | last %}
          <div class="cd-repo-slot" data-cd-repo="{{ repo | downcase | escape }}">
            <div class="cd-slot-head">
              <span class="bp-spec-id">REPO // {% if forloop.index < 10 %}0{% endif %}{{ forloop.index }}</span>
              <a href="https://github.com/{{ repo }}" target="_blank" rel="noopener noreferrer" class="cd-slot-link">
                {{ repo_short }} &#8599;
              </a>
            </div>
            <div class="cd-slot-card">
              {% include repository/repo.liquid repository=repo %}
            </div>
          </div>
        {% endfor %}
      </div>

      <p class="bp-empty" id="cd-repo-empty" style="display: none;">
        No repositories match that filter.
      </p>
    </section>
  {% endif %}
</div>

<script>
  document.addEventListener("DOMContentLoaded", () => {
    const input = document.getElementById("cd-repo-search");
    const slots = Array.from(document.querySelectorAll(".cd-repo-slot"));
    const empty = document.getElementById("cd-repo-empty");
    const countEl = document.getElementById("cd-shown-count");
    if (!input) return;

    input.addEventListener("input", () => {
      const q = (input.value || "").trim().toLowerCase();
      let shown = 0;
      slots.forEach((s) => {
        const hay = s.getAttribute("data-cd-repo") || "";
        const ok = !q || hay.includes(q);
        s.style.display = ok ? "" : "none";
        if (ok) shown += 1;
      });
      if (countEl) countEl.textContent = String(shown);
      empty.style.display = shown === 0 ? "block" : "none";
    });
  });
</script>
