---
layout: default
title: projects
permalink: /projects/
description: Selected machine learning, computer vision, and systems engineering projects.
nav: true
nav_order: 3
display_categories: [Personal, Academic]
---

{% assign all_projects = site.projects | where_exp: "p", "p.title != nil and p.title != ''" | sort: "importance" %}
{% assign total_projects = all_projects | size %}
{% assign personal_projects = all_projects | where: "category", "Personal" %}
{% assign academic_projects = all_projects | where: "category", "Academic" %}

<div class="pf-page">
  <header class="pf-header">
    <div class="pf-header-top">
      <div>
        <span class="pf-kicker">PORTFOLIO &middot; {{ total_projects }} PROJECTS</span>
        <h1 class="pf-title">Projects</h1>
        <p class="pf-subtitle">
          Applied machine learning, computer vision, data visualization, and full-stack AI systems built across research and personal exploration.
        </p>
      </div>
    </div>

    <div class="pf-toolbar">
      <div class="pf-filters" role="tablist" aria-label="Filter projects by category">
        <button type="button" role="tab" aria-selected="true" class="pf-pill is-active" data-pf-filter="all">
          All <span class="pf-count">{{ total_projects }}</span>
        </button>
        <button type="button" role="tab" aria-selected="false" class="pf-pill" data-pf-filter="Personal">
          Personal <span class="pf-count">{{ personal_projects | size }}</span>
        </button>
        <button type="button" role="tab" aria-selected="false" class="pf-pill" data-pf-filter="Academic">
          Academic <span class="pf-count">{{ academic_projects | size }}</span>
        </button>
      </div>

      <label class="pf-search" aria-label="Search projects">
        <i class="fa-solid fa-magnifying-glass"></i>
        <input type="search" id="pf-proj-search" placeholder="Search projects..." autocomplete="off">
      </label>
    </div>
  </header>

  <div class="pf-proj-grid" id="pf-proj-grid">
    {% for project in all_projects %}
      {% assign target_url = project.redirect | default: project.url | relative_url %}
      {% if project.redirect %}
        {% assign target_url = project.redirect %}
      {% endif %}
      {% assign is_github = false %}
      {% if target_url contains 'github.com' %}
        {% assign is_github = true %}
      {% endif %}

      <a
        href="{{ target_url }}"
        {% if project.redirect %}target="_blank" rel="noopener noreferrer"{% endif %}
        class="pf-proj-card"
        data-pf-cat="{{ project.category | default: 'Personal' }}"
        data-pf-search="{{ project.title | downcase | escape }} {{ project.description | downcase | escape }} {{ project.category | downcase | escape }}"
      >
        <div class="pf-proj-media">
          {% if project.img %}
            <img src="{{ project.img | relative_url }}" alt="{{ project.title | escape }}" loading="lazy">
          {% endif %}
          {% if project.category %}
            <span class="pf-cat-badge pf-cat-{{ project.category | downcase }}">{{ project.category }}</span>
          {% endif %}
        </div>

        <div class="pf-proj-body">
          <h2 class="pf-proj-title">{{ project.title }}</h2>
          {% if project.description %}
            <p class="pf-proj-desc">{{ project.description }}</p>
          {% endif %}
          <div class="pf-proj-foot">
            {% if is_github %}
              <span class="pf-link-label"><i class="fa-brands fa-github"></i> View on GitHub</span>
            {% else %}
              <span class="pf-link-label"><i class="fa-solid fa-arrow-up-right-from-square"></i> Live Demo</span>
            {% endif %}
            <span class="pf-arrow">&rarr;</span>
          </div>
        </div>
      </a>
    {% endfor %}
  </div>

  <p class="pf-empty" id="pf-proj-empty" style="display: none;">
    No projects match that search. Try another keyword or filter.
  </p>
</div>

<script>
  document.addEventListener("DOMContentLoaded", () => {
    const cards = Array.from(document.querySelectorAll(".pf-proj-card"));
    const pills = document.querySelectorAll("[data-pf-filter]");
    const search = document.getElementById("pf-proj-search");
    const empty = document.getElementById("pf-proj-empty");
    let activeCat = "all";

    function update() {
      const q = (search.value || "").trim().toLowerCase();
      let visible = 0;
      cards.forEach((c) => {
        const cat = c.getAttribute("data-pf-cat");
        const hay = c.getAttribute("data-pf-search") || "";
        const show = (activeCat === "all" || cat === activeCat) && (!q || hay.includes(q));
        c.style.display = show ? "" : "none";
        if (show) visible += 1;
      });
      empty.style.display = visible === 0 ? "block" : "none";
    }

    pills.forEach((p) => {
      p.addEventListener("click", () => {
        activeCat = p.getAttribute("data-pf-filter");
        pills.forEach((b) => {
          const on = b === p;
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
  data-message="If you appreciate my work, please consider supporting me with a coffee. Your generosity fuels my passion to create, contribute, and innovate."
  data-color="#5F7FFF"
  data-position="Right"
  data-x_margin="14"
  data-y_margin="14">
</script>
