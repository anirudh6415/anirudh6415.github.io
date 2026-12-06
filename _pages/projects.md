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

{% assign p_maryland = all_projects | where: "title", "Mapping Accident Trends and Patterns in Maryland" | first %}
{% assign p_floral = all_projects | where: "title", "Superhero Floral Exhibit" | first %}
{% assign p_hotel = all_projects | where: "title", "AI Hotel Reservation Prediction System" | first %}
{% assign p_cold = all_projects | where: "title", "ColdThread - Personalized Email Automation Tool" | first %}
{% assign p_dino = all_projects | where: "title", "Mask DINO + Guided Distillation for Semi-Supervised Instance Segmentation" | first %}

{% assign flagships = "" | split: "," %}
{% if p_maryland %}{% assign flagships = flagships | push: p_maryland %}{% endif %}
{% if p_floral %}{% assign flagships = flagships | push: p_floral %}{% endif %}
{% if p_hotel %}{% assign flagships = flagships | push: p_hotel %}{% endif %}
{% if p_cold %}{% assign flagships = flagships | push: p_cold %}{% endif %}
{% if p_dino %}{% assign flagships = flagships | push: p_dino %}{% endif %}

{% assign dom_viz = "" | split: "," %}
{% assign dom_ai = "" | split: "," %}
{% assign dom_med = "" | split: "," %}

{% for p in all_projects %}
  {% assign t = p.title | downcase %}
  {% if t contains "maryland" or t contains "floral" or t contains "statistical" %}
    {% assign dom_viz = dom_viz | push: p %}
  {% elsif t contains "hotel" or t contains "coldthread" or t contains "anime" or t contains "dino" or t contains "yolo" %}
    {% assign dom_ai = dom_ai | push: p %}
  {% else %}
    {% assign dom_med = dom_med | push: p %}
  {% endif %}
{% endfor %}

<div class="pl-page">
  <!-- 1. CLEAN PRODUCT LAUNCH HEADER -->
  <header class="pl-head">
    <span class="pl-kicker">PRODUCT SHOWCASE &middot; {{ total_projects }} PROJECTS</span>
    <h1 class="pl-title">Projects</h1>
    <p class="pl-sub">
      Flagship interactive dashboards, full-stack AI systems, and computer vision research.
    </p>
  </header>

  <!-- 2. FLAGSHIP CAROUSEL STAGE -->
  <section class="pl-carousel-section" aria-label="Flagship projects carousel">
    <div class="pl-stage-bar">
      <span class="pl-stage-label">FLAGSHIP HIGHLIGHTS</span>
      <div class="pl-stage-nav">
        <span class="pl-counter" id="pl-counter">01 / 0{{ flagships | size }}</span>
        <button type="button" class="pl-nav-btn" id="pl-prev" aria-label="Previous flagship project">&larr;</button>
        <button type="button" class="pl-nav-btn" id="pl-next" aria-label="Next flagship project">&rarr;</button>
      </div>
    </div>

    <div class="pl-viewport" id="pl-viewport">
      {% for fp in flagships %}
        {% assign fp_url = fp.redirect | default: fp.url | relative_url %}
        {% if fp.redirect %}{% assign fp_url = fp.redirect %}{% endif %}
        {% assign fp_gh = false %}
        {% if fp_url contains 'github.com' %}{% assign fp_gh = true %}{% endif %}

        <article class="pl-slide{% if forloop.first %} is-active{% endif %}" data-pl-slide="{{ forloop.index0 }}">
          <a
            href="{{ fp_url }}"
            {% if fp.redirect %}target="_blank" rel="noopener noreferrer"{% endif %}
            class="pl-slide-media"
          >
            {% if fp.img %}
              <img src="{{ fp.img | relative_url }}" alt="{{ fp.title | escape }}" loading="eager">
            {% endif %}
          </a>

          <div class="pl-slide-copy">
            <div class="pl-slide-meta">
              <span class="pl-pill">{{ fp.category }}</span>
              <span class="pl-slide-idx">FLAGSHIP 0{{ forloop.index }}</span>
            </div>
            <h2 class="pl-slide-title">{{ fp.title }}</h2>
            {% if fp.description %}
              <p class="pl-slide-desc">{{ fp.description }}</p>
            {% endif %}
            <a
              href="{{ fp_url }}"
              {% if fp.redirect %}target="_blank" rel="noopener noreferrer"{% endif %}
              class="pl-slide-cta"
            >
              {% if fp_gh %}
                <i class="fa-brands fa-github"></i> View on GitHub <span>&#8599;</span>
              {% else %}
                Launch Interactive Project <span>&#8599;</span>
              {% endif %}
            </a>
          </div>
        </article>
      {% endfor %}
    </div>

    <!-- Interactive Slide Selector Strip -->
    <div class="pl-dots" role="tablist" aria-label="Select flagship project">
      {% for fp in flagships %}
        <button
          type="button"
          role="tab"
          aria-selected="{% if forloop.first %}true{% else %}false{% endif %}"
          class="pl-dot-btn{% if forloop.first %} is-active{% endif %}"
          data-pl-goto="{{ forloop.index0 }}"
        >
          <span class="pl-dot-num">0{{ forloop.index }}</span>
          <span class="pl-dot-label">{{ fp.title | truncate: 28 }}</span>
        </button>
      {% endfor %}
    </div>
  </section>

  <!-- 3. EXPANDABLE DOMAIN DRAWERS (ALL 15 PROJECTS) -->
  <section class="pl-drawers" aria-label="Projects by domain">
    <div class="pl-drawers-head">
      <span class="pl-kicker">ALL PROJECTS BY DOMAIN</span>
      <h2 class="pl-drawers-title">Explore the Archive</h2>
    </div>

    <!-- Drawer 01: Interactive Data Visualization & Learning -->
    <details class="pl-drawer" open>
      <summary class="pl-drawer-summary">
        <div class="pl-drawer-left">
          <span class="pl-drawer-num">01</span>
          <div>
            <span class="pl-drawer-name">Interactive Data Visualization &amp; Statistical Learning</span>
            <span class="pl-drawer-hint">Geospatial dashboards, D3.js exhibits, and statistical modeling</span>
          </div>
        </div>
        <div class="pl-drawer-right">
          <span class="pl-drawer-count">{{ dom_viz | size }} builds</span>
          <span class="pl-chev" aria-hidden="true">+</span>
        </div>
      </summary>
      <div class="pl-drawer-list">
        {% for project in dom_viz %}
          {% assign target_url = project.redirect | default: project.url | relative_url %}
          {% if project.redirect %}{% assign target_url = project.redirect %}{% endif %}
          {% assign is_gh = false %}
          {% if target_url contains 'github.com' %}{% assign is_gh = true %}{% endif %}
          <a href="{{ target_url }}" {% if project.redirect %}target="_blank" rel="noopener noreferrer"{% endif %} class="pl-row">
            <div class="pl-row-thumb">
              {% if project.img %}<img src="{{ project.img | relative_url }}" alt="{{ project.title | escape }}" loading="lazy">{% endif %}
            </div>
            <div class="pl-row-body">
              <h3>{{ project.title }}</h3>
              {% if project.description %}<p>{{ project.description }}</p>{% endif %}
            </div>
            <span class="pl-row-link">{% if is_gh %}GitHub &#8599;{% else %}Live Demo &#8599;{% endif %}</span>
          </a>
        {% endfor %}
      </div>
    </details>

    <!-- Drawer 02: AI Systems, MLOps & Applications -->
    <details class="pl-drawer" open>
      <summary class="pl-drawer-summary">
        <div class="pl-drawer-left">
          <span class="pl-drawer-num">02</span>
          <div>
            <span class="pl-drawer-name">AI Systems, MLOps &amp; Applied ML</span>
            <span class="pl-drawer-hint">End-to-end pipelines, recommenders, automation tools, and object detection</span>
          </div>
        </div>
        <div class="pl-drawer-right">
          <span class="pl-drawer-count">{{ dom_ai | size }} builds</span>
          <span class="pl-chev" aria-hidden="true">+</span>
        </div>
      </summary>
      <div class="pl-drawer-list">
        {% for project in dom_ai %}
          {% assign target_url = project.redirect | default: project.url | relative_url %}
          {% if project.redirect %}{% assign target_url = project.redirect %}{% endif %}
          {% assign is_gh = false %}
          {% if target_url contains 'github.com' %}{% assign is_gh = true %}{% endif %}
          <a href="{{ target_url }}" {% if project.redirect %}target="_blank" rel="noopener noreferrer"{% endif %} class="pl-row">
            <div class="pl-row-thumb">
              {% if project.img %}<img src="{{ project.img | relative_url }}" alt="{{ project.title | escape }}" loading="lazy">{% endif %}
            </div>
            <div class="pl-row-body">
              <h3>{{ project.title }}</h3>
              {% if project.description %}<p>{{ project.description }}</p>{% endif %}
            </div>
            <span class="pl-row-link">{% if is_gh %}GitHub &#8599;{% else %}Live Demo &#8599;{% endif %}</span>
          </a>
        {% endfor %}
      </div>
    </details>

    <!-- Drawer 03: Medical Imaging & Computer Vision Research -->
    <details class="pl-drawer">
      <summary class="pl-drawer-summary">
        <div class="pl-drawer-left">
          <span class="pl-drawer-num">03</span>
          <div>
            <span class="pl-drawer-name">Medical Imaging &amp; Computer Vision Research</span>
            <span class="pl-drawer-hint">CT/X-ray segmentation, Swin Transformers, depth estimation, and clustering</span>
          </div>
        </div>
        <div class="pl-drawer-right">
          <span class="pl-drawer-count">{{ dom_med | size }} builds</span>
          <span class="pl-chev" aria-hidden="true">+</span>
        </div>
      </summary>
      <div class="pl-drawer-list">
        {% for project in dom_med %}
          {% assign target_url = project.redirect | default: project.url | relative_url %}
          {% if project.redirect %}{% assign target_url = project.redirect %}{% endif %}
          {% assign is_gh = false %}
          {% if target_url contains 'github.com' %}{% assign is_gh = true %}{% endif %}
          <a href="{{ target_url }}" {% if project.redirect %}target="_blank" rel="noopener noreferrer"{% endif %} class="pl-row">
            <div class="pl-row-thumb">
              {% if project.img %}<img src="{{ project.img | relative_url }}" alt="{{ project.title | escape }}" loading="lazy">{% endif %}
            </div>
            <div class="pl-row-body">
              <h3>{{ project.title }}</h3>
              {% if project.description %}<p>{{ project.description }}</p>{% endif %}
            </div>
            <span class="pl-row-link">{% if is_gh %}GitHub &#8599;{% else %}Live Demo &#8599;{% endif %}</span>
          </a>
        {% endfor %}
      </div>
    </details>
  </section>
</div>

<script>
  document.addEventListener("DOMContentLoaded", () => {
    const slides = Array.from(document.querySelectorAll(".pl-slide"));
    const dots = Array.from(document.querySelectorAll(".pl-dot-btn"));
    const counter = document.getElementById("pl-counter");
    let current = 0;

    function goTo(idx) {
      if (!slides.length) return;
      current = (idx + slides.length) % slides.length;
      slides.forEach((s, i) => s.classList.toggle("is-active", i === current));
      dots.forEach((d, i) => {
        const on = i === current;
        d.classList.toggle("is-active", on);
        d.setAttribute("aria-selected", on ? "true" : "false");
      });
      if (counter) {
        counter.textContent = `0${current + 1} / 0${slides.length}`;
      }
    }

    document.getElementById("pl-prev").addEventListener("click", () => goTo(current - 1));
    document.getElementById("pl-next").addEventListener("click", () => goTo(current + 1));
    dots.forEach((d) => {
      d.addEventListener("click", () => goTo(Number(d.getAttribute("data-pl-goto"))));
    });

    document.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
      if (e.key === "ArrowLeft") goTo(current - 1);
      if (e.key === "ArrowRight") goTo(current + 1);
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
