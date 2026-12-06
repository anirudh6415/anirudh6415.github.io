---
layout: default
title: projects
permalink: /projects/
description: Applied machine learning, computer vision, geospatial dashboards, and full-stack AI systems.
nav: true
nav_order: 3
display_categories: [Personal, Academic]
---

<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;1,400&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">

{% assign all_projects = site.projects | where_exp: "p", "p.title != nil and p.title != ''" | sort: "importance" %}
{% assign total_projects = all_projects | size %}
{% assign personal_projects = all_projects | where: "category", "Personal" %}
{% assign academic_projects = all_projects | where: "category", "Academic" %}
{% assign featured_proj = all_projects | where: "title", "Mapping Accident Trends and Patterns in Maryland" | first %}

<div class="pj-page">
  <!-- 1. QUIET EDITORIAL HEADER -->
  <header class="pj-head">
    <div class="pj-head-top">
      <div>
        <span class="pj-kicker">SELECTED WORKS &middot; {{ total_projects }} PROJECTS</span>
        <h1 class="pj-title">Projects</h1>
        <p class="pj-sub">
          Applied machine learning, computer vision, geospatial dashboards, and full-stack AI systems.
        </p>
      </div>
    </div>

    <div class="pj-toolbar">
      <div class="pj-filters" role="tablist" aria-label="Filter projects">
        <button type="button" role="tab" aria-selected="true" class="pj-filter is-active" data-pj-filter="all">
          All ({{ total_projects }})
        </button>
        <button type="button" role="tab" aria-selected="false" class="pj-filter" data-pj-filter="Personal">
          Personal ({{ personal_projects | size }})
        </button>
        <button type="button" role="tab" aria-selected="false" class="pj-filter" data-pj-filter="Academic">
          Academic ({{ academic_projects | size }})
        </button>
      </div>

      <label class="pj-search" aria-label="Search projects">
        <i class="fa-solid fa-magnifying-glass"></i>
        <input type="search" id="pj-search" placeholder="Search projects..." autocomplete="off">
      </label>
    </div>
  </header>

  <!-- 2. FULL-BLEED FEATURED SHOWCASE: MAPPING ACCIDENT TRENDS IN MARYLAND -->
  {% if featured_proj %}
    <section
      class="pj-feature pj-bleed"
      id="pj-feature"
      style="--pj-feat-bg: url('{{ featured_proj.img | relative_url }}');"
    >
      <div class="pj-feat-backdrop" aria-hidden="true"></div>
      <div class="pj-feat-inner">
        <div class="pj-feat-grid">
          <a
            href="{{ featured_proj.redirect }}"
            target="_blank"
            rel="noopener noreferrer"
            class="pj-feat-frame"
          >
            <img src="{{ featured_proj.img | relative_url }}" alt="{{ featured_proj.title | escape }}" loading="eager">
          </a>

          <div class="pj-feat-copy">
            <span class="pj-feat-kicker">FEATURED PROJECT &middot; GEOSPATIAL VISUALIZATION</span>
            <h2 class="pj-feat-title">{{ featured_proj.title }}</h2>
            <p class="pj-feat-desc">{{ featured_proj.description }}</p>

            <div class="pj-feat-tags">
              <span>Geospatial Maps</span>
              <span>Interactive Charts</span>
              <span>Montgomery County, MD</span>
              <span>Data Visualization</span>
            </div>

            <a
              href="{{ featured_proj.redirect }}"
              target="_blank"
              rel="noopener noreferrer"
              class="pj-feat-btn"
            >
              Launch Interactive Dashboard <span aria-hidden="true">&#8599;</span>
            </a>
          </div>
        </div>
      </div>
    </section>
  {% endif %}

  <!-- 3. VISUAL STUDIO PROJECT GALLERY -->
  <section class="pj-gallery-section">
    <div class="pj-grid" id="pj-grid">
      {% for project in all_projects %}
        {% assign target_url = project.redirect | default: project.url | relative_url %}
        {% if project.redirect %}{% assign target_url = project.redirect %}{% endif %}
        {% assign is_github = false %}
        {% if target_url contains 'github.com' %}{% assign is_github = true %}{% endif %}

        <a
          href="{{ target_url }}"
          {% if project.redirect %}target="_blank" rel="noopener noreferrer"{% endif %}
          class="pj-item"
          data-pj-cat="{{ project.category | default: 'Personal' }}"
          data-pj-search="{{ project.title | downcase | escape }} {{ project.description | downcase | escape }} {{ project.category | downcase | escape }}"
        >
          <div class="pj-thumb">
            {% if project.img %}
              <img src="{{ project.img | relative_url }}" alt="{{ project.title | escape }}" loading="lazy">
            {% endif %}
            {% if project.category %}
              <span class="pj-badge">{{ project.category }}</span>
            {% endif %}
          </div>

          <div class="pj-meta">
            <div class="pj-meta-top">
              <span class="pj-num">{% if forloop.index < 10 %}0{% endif %}{{ forloop.index }}</span>
              <span class="pj-dest">
                {% if is_github %}GitHub &#8599;{% else %}Live Demo &#8599;{% endif %}
              </span>
            </div>
            <h2 class="pj-item-title">{{ project.title }}</h2>
            {% if project.description %}
              <p class="pj-item-desc">{{ project.description }}</p>
            {% endif %}
          </div>
        </a>
      {% endfor %}
    </div>

    <p class="pj-empty" id="pj-empty" style="display: none;">
      No projects match that search. Try another keyword or filter.
    </p>
  </section>
</div>

<script>
  document.addEventListener("DOMContentLoaded", () => {
    const items = Array.from(document.querySelectorAll(".pj-item"));
    const filters = document.querySelectorAll("[data-pj-filter]");
    const search = document.getElementById("pj-search");
    const empty = document.getElementById("pj-empty");
    const feature = document.getElementById("pj-feature");
    let current = "all";

    function apply() {
      const q = (search.value || "").trim().toLowerCase();
      let count = 0;
      items.forEach((el) => {
        const cat = el.getAttribute("data-pj-cat");
        const hay = el.getAttribute("data-pj-search") || "";
        const show = (current === "all" || cat === current) && (!q || hay.includes(q));
        el.style.display = show ? "" : "none";
        if (show) count += 1;
      });
      if (feature) {
        feature.style.display = current === "all" && !q ? "" : "none";
      }
      empty.style.display = count === 0 ? "block" : "none";
    }

    filters.forEach((btn) => {
      btn.addEventListener("click", () => {
        current = btn.getAttribute("data-pj-filter");
        filters.forEach((b) => {
          const on = b === btn;
          b.classList.toggle("is-active", on);
          b.setAttribute("aria-selected", on ? "true" : "false");
        });
        apply();
      });
    });

    search.addEventListener("input", apply);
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
