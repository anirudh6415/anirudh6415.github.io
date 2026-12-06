---
layout: default
title: projects
permalink: /projects/
description: Selected machine learning, computer vision, and systems engineering projects.
nav: true
nav_order: 3
display_categories: [Personal, Academic]
---

<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;1,400&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">

{% assign all_projects = site.projects | where_exp: "p", "p.title != nil and p.title != ''" | sort: "importance" %}
{% assign total_projects = all_projects | size %}
{% assign personal_projects = all_projects | where: "category", "Personal" %}
{% assign academic_projects = all_projects | where: "category", "Academic" %}
{% assign spotlight = all_projects | where: "title", "AI Hotel Reservation Prediction System" | first %}
{% unless spotlight %}{% assign spotlight = all_projects | first %}{% endunless %}

<div class="bp-page">
  <!-- 1. FULL-BLEED ARCHITECTURAL BLUEPRINT HERO -->
  <section class="bp-hero bp-bleed">
    <div class="bp-inner">
      <div class="bp-hero-row">
        <div>
          <span class="bp-kicker">ENGINEERING ARCHIVE &middot; {{ total_projects }} BUILDS</span>
          <h1 class="bp-title">Projects</h1>
          <p class="bp-lead">
            End-to-end machine learning pipelines, vision models, interactive data visualizations, and applied AI tools.
          </p>
        </div>

        <div class="bp-metrics-box">
          <div class="bp-metric">
            <span class="bp-metric-val">{{ total_projects }}</span>
            <span class="bp-metric-lbl">Total Builds</span>
          </div>
          <div class="bp-metric">
            <span class="bp-metric-val">{{ personal_projects | size }}</span>
            <span class="bp-metric-lbl">Personal</span>
          </div>
          <div class="bp-metric">
            <span class="bp-metric-val">{{ academic_projects | size }}</span>
            <span class="bp-metric-lbl">Academic</span>
          </div>
        </div>
      </div>

      <!-- Filter Bar & Search -->
      <div class="bp-toolbar">
        <div class="bp-filters" role="tablist" aria-label="Filter projects">
          <button type="button" role="tab" aria-selected="true" class="bp-tab is-active" data-bp-filter="all">
            All <span class="bp-tab-num">{{ total_projects }}</span>
          </button>
          <button type="button" role="tab" aria-selected="false" class="bp-tab" data-bp-filter="Personal">
            Personal <span class="bp-tab-num">{{ personal_projects | size }}</span>
          </button>
          <button type="button" role="tab" aria-selected="false" class="bp-tab" data-bp-filter="Academic">
            Academic <span class="bp-tab-num">{{ academic_projects | size }}</span>
          </button>
        </div>

        <label class="bp-search" aria-label="Search projects">
          <i class="fa-solid fa-magnifying-glass"></i>
          <input type="search" id="bp-proj-search" placeholder="Search builds, models, topics..." autocomplete="off">
        </label>
      </div>
    </div>
  </section>

  <!-- 2. FEATURED SPOTLIGHT SHOWCASE -->
  {% if spotlight %}
    {% assign spot_url = spotlight.redirect | default: spotlight.url | relative_url %}
    {% if spotlight.redirect %}{% assign spot_url = spotlight.redirect %}{% endif %}
    <section class="bp-spotlight-wrap" id="bp-spotlight">
      <a
        href="{{ spot_url }}"
        {% if spotlight.redirect %}target="_blank" rel="noopener noreferrer"{% endif %}
        class="bp-spotlight"
      >
        <div class="bp-spot-media">
          {% if spotlight.img %}
            <img src="{{ spotlight.img | relative_url }}" alt="{{ spotlight.title | escape }}" loading="eager">
          {% endif %}
          <span class="bp-spot-tag">FEATURED BUILD</span>
        </div>
        <div class="bp-spot-copy">
          <span class="bp-spec-id">SPEC // 00 &middot; {{ spotlight.category | upcase }}</span>
          <h2 class="bp-spot-title">{{ spotlight.title }}</h2>
          {% if spotlight.description %}
            <p class="bp-spot-desc">{{ spotlight.description }}</p>
          {% endif %}
          <span class="bp-spot-cta">
            Inspect Architecture &amp; Code <i class="fa-solid fa-arrow-right"></i>
          </span>
        </div>
      </a>
    </section>
  {% endif %}

  <!-- 3. NUMBERED SPEC-SHEET PROJECT GRID -->
  <section class="bp-grid-section">
    <div class="bp-proj-grid" id="bp-proj-grid">
      {% for project in all_projects %}
        {% assign target_url = project.redirect | default: project.url | relative_url %}
        {% if project.redirect %}{% assign target_url = project.redirect %}{% endif %}
        {% assign is_github = false %}
        {% if target_url contains 'github.com' %}{% assign is_github = true %}{% endif %}

        <a
          href="{{ target_url }}"
          {% if project.redirect %}target="_blank" rel="noopener noreferrer"{% endif %}
          class="bp-card"
          data-bp-cat="{{ project.category | default: 'Personal' }}"
          data-bp-search="{{ project.title | downcase | escape }} {{ project.description | downcase | escape }} {{ project.category | downcase | escape }}"
        >
          <div class="bp-card-bar">
            <span class="bp-spec-id">PRJ // {% if forloop.index < 10 %}0{% endif %}{{ forloop.index }}</span>
            <span class="bp-cat-pill bp-cat-{{ project.category | downcase }}">{{ project.category }}</span>
          </div>

          <div class="bp-card-media">
            {% if project.img %}
              <img src="{{ project.img | relative_url }}" alt="{{ project.title | escape }}" loading="lazy">
            {% endif %}
          </div>

          <div class="bp-card-body">
            <h2 class="bp-card-title">{{ project.title }}</h2>
            {% if project.description %}
              <p class="bp-card-desc">{{ project.description }}</p>
            {% endif %}
          </div>

          <div class="bp-card-foot">
            {% if is_github %}
              <span><i class="fa-brands fa-github"></i> Source on GitHub</span>
            {% else %}
              <span><i class="fa-solid fa-globe"></i> Interactive Demo</span>
            {% endif %}
            <span class="bp-foot-arrow">&#8599;</span>
          </div>
        </a>
      {% endfor %}
    </div>

    <p class="bp-empty" id="bp-proj-empty" style="display: none;">
      No builds match that query. Try clearing your filter or search.
    </p>
  </section>
</div>

<script>
  document.addEventListener("DOMContentLoaded", () => {
    const cards = Array.from(document.querySelectorAll(".bp-card"));
    const tabs = document.querySelectorAll("[data-bp-filter]");
    const search = document.getElementById("bp-proj-search");
    const empty = document.getElementById("bp-proj-empty");
    const spotlight = document.getElementById("bp-spotlight");
    let active = "all";

    function filterCards() {
      const q = (search.value || "").trim().toLowerCase();
      let shown = 0;
      cards.forEach((c) => {
        const cat = c.getAttribute("data-bp-cat");
        const hay = c.getAttribute("data-bp-search") || "";
        const ok = (active === "all" || cat === active) && (!q || hay.includes(q));
        c.style.display = ok ? "" : "none";
        if (ok) shown += 1;
      });
      if (spotlight) {
        spotlight.style.display = active === "all" && !q ? "" : "none";
      }
      empty.style.display = shown === 0 ? "block" : "none";
    }

    tabs.forEach((t) => {
      t.addEventListener("click", () => {
        active = t.getAttribute("data-bp-filter");
        tabs.forEach((b) => {
          const on = b === t;
          b.classList.toggle("is-active", on);
          b.setAttribute("aria-selected", on ? "true" : "false");
        });
        filterCards();
      });
    });

    search.addEventListener("input", filterCards);
  });
</script>

<script
  data-name="BMC-Widget"
  data-cfasync="false"
  src="https://cdnjs.buymeacoffee.com/1.0.0/widget.prod.min.js"
  data-id="akaniyarp"
  data-description="Support me on Buy me a coffee!"
  data-message="If you appreciate my work, please consider supporting me with a coffee. Your generosity fuels my passion to create, contribute, and innovate."
  data-color="#5F7FFF"
  data-position="Right"
  data-x_margin="14"
  data-y_margin="14">
</script>
