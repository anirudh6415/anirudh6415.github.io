---
layout: default
title: projects
permalink: /projects/
description: Applied machine learning, computer vision, interactive visualizations, and AI systems.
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
{% assign maryland = all_projects | where: "title", "Mapping Accident Trends and Patterns in Maryland" | first %}
{% assign floral = all_projects | where: "title", "Superhero Floral Exhibit" | first %}

<div class="bn-page">
  <!-- 1. CLEAN EDITORIAL HEADER -->
  <header class="bn-head">
    <span class="bn-kicker">BENTO SHOWCASE &middot; {{ total_projects }} PROJECTS</span>
    <h1 class="bn-title">Projects</h1>
    <p class="bn-sub">
      Interactive data visualizations, computer vision models, and applied machine learning systems.
    </p>

    <div class="bn-toolbar">
      <div class="bn-filters" role="tablist" aria-label="Filter projects">
        <button type="button" role="tab" aria-selected="true" class="bn-filter is-active" data-bn-filter="all">
          All ({{ total_projects }})
        </button>
        <button type="button" role="tab" aria-selected="false" class="bn-filter" data-bn-filter="Personal">
          Personal ({{ personal_projects | size }})
        </button>
        <button type="button" role="tab" aria-selected="false" class="bn-filter" data-bn-filter="Academic">
          Academic ({{ academic_projects | size }})
        </button>
      </div>

      <label class="bn-search" aria-label="Search projects">
        <i class="fa-solid fa-magnifying-glass"></i>
        <input type="search" id="bn-search" placeholder="Search projects..." autocomplete="off">
      </label>
    </div>
  </header>

  <!-- 2. ASYMMETRIC BENTO SHOWCASE WALL -->
  <section class="bn-wall" id="bn-wall">
    <!-- Hero Featured Pair: Maryland Accidents (span 7) + Superhero Floral Exhibit (span 5) -->
    {% if maryland %}
      <a
        href="{{ maryland.redirect }}"
        target="_blank"
        rel="noopener noreferrer"
        class="bn-tile bn-hero-wide"
        data-bn-cat="{{ maryland.category }}"
        data-bn-search="{{ maryland.title | downcase | escape }} {{ maryland.description | downcase | escape }} geospatial dashboard academic"
      >
        <img src="{{ maryland.img | relative_url }}" alt="{{ maryland.title | escape }}" loading="eager">
        <div class="bn-scrim bn-scrim-strong"></div>
        <div class="bn-top-row">
          <span class="bn-pill bn-pill-gold">FEATURED &middot; LIVE DASHBOARD</span>
          <span class="bn-pill">{{ maryland.category }}</span>
        </div>
        <div class="bn-content">
          <h2 class="bn-tile-title bn-title-lg">{{ maryland.title }}</h2>
          <p class="bn-tile-desc">{{ maryland.description }}</p>
          <span class="bn-cta">Launch Dashboard <span>&#8599;</span></span>
        </div>
      </a>
    {% endif %}

    {% if floral %}
      <a
        href="{{ floral.redirect }}"
        target="_blank"
        rel="noopener noreferrer"
        class="bn-tile bn-hero-tall"
        data-bn-cat="{{ floral.category }}"
        data-bn-search="{{ floral.title | downcase | escape }} {{ floral.description | downcase | escape }} d3 visualization academic"
      >
        <img src="{{ floral.img | relative_url }}" alt="{{ floral.title | escape }}" loading="eager">
        <div class="bn-scrim bn-scrim-strong"></div>
        <div class="bn-top-row">
          <span class="bn-pill bn-pill-gold">FEATURED &middot; D3.JS EXHIBIT</span>
          <span class="bn-pill">{{ floral.category }}</span>
        </div>
        <div class="bn-content">
          <h2 class="bn-tile-title bn-title-lg">{{ floral.title }}</h2>
          <p class="bn-tile-desc">{{ floral.description }}</p>
          <span class="bn-cta">Explore Exhibit <span>&#8599;</span></span>
        </div>
      </a>
    {% endif %}

    <!-- Remaining 13 Projects: Animated GIFs get wide 6-col cinema tiles; others get 4-col visual tiles -->
    {% for project in all_projects %}
      {% if project.title == "Mapping Accident Trends and Patterns in Maryland" or project.title == "Superhero Floral Exhibit" %}
        {% continue %}
      {% endif %}

      {% assign target_url = project.redirect | default: project.url | relative_url %}
      {% if project.redirect %}{% assign target_url = project.redirect %}{% endif %}
      {% assign is_gif = false %}
      {% if project.img contains '.gif' %}{% assign is_gif = true %}{% endif %}
      {% assign is_github = false %}
      {% if target_url contains 'github.com' %}{% assign is_github = true %}{% endif %}

      <a
        href="{{ target_url }}"
        {% if project.redirect %}target="_blank" rel="noopener noreferrer"{% endif %}
        class="bn-tile {% if is_gif %}bn-wide{% else %}bn-std{% endif %}"
        data-bn-cat="{{ project.category | default: 'Personal' }}"
        data-bn-search="{{ project.title | downcase | escape }} {{ project.description | downcase | escape }} {{ project.category | downcase | escape }}"
      >
        {% if project.img %}
          <img src="{{ project.img | relative_url }}" alt="{{ project.title | escape }}" loading="lazy">
        {% endif %}
        <div class="bn-scrim"></div>

        <div class="bn-top-row">
          <span class="bn-pill">{{ project.category }}</span>
          {% if is_gif %}
            <span class="bn-pill bn-pill-live"><span class="bn-dot"></span> DEMO GIF</span>
          {% endif %}
        </div>

        <div class="bn-content">
          <h2 class="bn-tile-title">{{ project.title }}</h2>
          {% if project.description %}
            <p class="bn-tile-desc">{{ project.description }}</p>
          {% endif %}
          <span class="bn-mini-link">
            {% if is_github %}<i class="fa-brands fa-github"></i> GitHub &#8599;{% else %}Live Demo &#8599;{% endif %}
          </span>
        </div>
      </a>
    {% endfor %}
  </section>

  <p class="bn-empty" id="bn-empty" style="display: none;">
    No projects match that search. Try another keyword or filter.
  </p>
</div>

<script>
  document.addEventListener("DOMContentLoaded", () => {
    const tiles = Array.from(document.querySelectorAll(".bn-tile"));
    const filters = document.querySelectorAll("[data-bn-filter]");
    const search = document.getElementById("bn-search");
    const empty = document.getElementById("bn-empty");
    let current = "all";

    function update() {
      const q = (search.value || "").trim().toLowerCase();
      let shown = 0;
      tiles.forEach((tile) => {
        const cat = tile.getAttribute("data-bn-cat");
        const hay = tile.getAttribute("data-bn-search") || "";
        const ok = (current === "all" || cat === current) && (!q || hay.includes(q));
        tile.style.display = ok ? "" : "none";
        if (ok) shown += 1;
      });
      empty.style.display = shown === 0 ? "block" : "none";
    }

    filters.forEach((btn) => {
      btn.addEventListener("click", () => {
        current = btn.getAttribute("data-bn-filter");
        filters.forEach((b) => {
          const on = b === btn;
          b.classList.toggle("is-active", on);
          b.setAttribute("aria-selected", on ? "true" : "false");
        });
        update();
      });
    });

    search.addEventListener("input", update);
  });
</script>

<script
  data-name="BMC-Widget"
  data-cfasync="false"
  src="https://cdnjs.buymeacoffee.com/1.0.0/widget.prod.min.js"
  data-id="akaniyarp"
  data-description="Support me on Buy me a coffee!"
  data-message=""
  data-color="#5F7FFF"
  data-position="Right"
  data-x_margin="14"
  data-y_margin="14">
</script>
