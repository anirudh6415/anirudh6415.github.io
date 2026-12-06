---
layout: default
title: projects
permalink: /projects/
description: Selected work in machine learning, computer vision, and interactive visualization.
nav: true
nav_order: 3
display_categories: [Personal, Academic]
---

<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;1,400&family=Inter:wght@300;400;500&display=swap" rel="stylesheet">

{% assign all_projects = site.projects | where_exp: "p", "p.title != nil and p.title != ''" | sort: "importance" %}
{% assign p_maryland = all_projects | where: "title", "Mapping Accident Trends and Patterns in Maryland" | first %}
{% assign p_floral = all_projects | where: "title", "Superhero Floral Exhibit" | first %}

{% assign ordered = "" | split: "," %}
{% if p_maryland %}{% assign ordered = ordered | push: p_maryland %}{% endif %}
{% if p_floral %}{% assign ordered = ordered | push: p_floral %}{% endif %}
{% for p in all_projects %}
  {% if p.title == "Mapping Accident Trends and Patterns in Maryland" or p.title == "Superhero Floral Exhibit" %}
    {% continue %}
  {% endif %}
  {% assign ordered = ordered | push: p %}
{% endfor %}

<div class="cs-page">
  <header class="cs-head">
    <h1 class="cs-title">Projects</h1>
    <p class="cs-sub">Selected work in machine learning, computer vision, and interactive visualization.</p>

    <nav class="cs-filters" role="tablist" aria-label="Filter projects">
      <button type="button" role="tab" aria-selected="true" class="cs-filter is-active" data-cs-filter="all">All</button>
      <button type="button" role="tab" aria-selected="false" class="cs-filter" data-cs-filter="Personal">Personal</button>
      <button type="button" role="tab" aria-selected="false" class="cs-filter" data-cs-filter="Academic">Academic</button>
    </nav>
  </header>

  <section class="cs-grid" id="cs-grid">
    {% for project in ordered %}
      {% assign target_url = project.redirect | default: project.url | relative_url %}
      {% if project.redirect %}{% assign target_url = project.redirect %}{% endif %}
      {% assign is_gh = false %}
      {% if target_url contains 'github.com' %}{% assign is_gh = true %}{% endif %}

      <a
        href="{{ target_url }}"
        {% if project.redirect %}target="_blank" rel="noopener noreferrer"{% endif %}
        class="cs-card"
        data-cs-cat="{{ project.category | default: 'Personal' }}"
      >
        <div class="cs-media">
          {% if project.img %}
            <img src="{{ project.img | relative_url }}" alt="{{ project.title | escape }}" loading="{% if forloop.index <= 2 %}eager{% else %}lazy{% endif %}">
          {% endif %}
        </div>

        <div class="cs-body">
          <div class="cs-meta">
            <span>{{ project.category }}</span>
            <span class="cs-dot">&middot;</span>
            <span>{% if is_gh %}GitHub &#8599;{% else %}Live &#8599;{% endif %}</span>
          </div>
          <h2 class="cs-card-title">{{ project.title }}</h2>
          {% if project.description %}
            <p class="cs-card-desc">{{ project.description }}</p>
          {% endif %}
        </div>
      </a>
    {% endfor %}
  </section>
</div>

<script>
  document.addEventListener("DOMContentLoaded", () => {
    const cards = Array.from(document.querySelectorAll(".cs-card"));
    const btns = document.querySelectorAll("[data-cs-filter]");

    btns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const filter = btn.getAttribute("data-cs-filter");
        btns.forEach((b) => {
          const active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-selected", active ? "true" : "false");
        });
        cards.forEach((c) => {
          const cat = c.getAttribute("data-cs-cat");
          c.style.display = filter === "all" || cat === filter ? "" : "none";
        });
      });
    });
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
