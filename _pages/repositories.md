---
layout: default
permalink: /repositories/
title: repositories
description: Open-source projects, research implementations, and experiments on GitHub.
nav: true
nav_order: 4
---

{% assign gh_users = site.data.repositories.github_users %}
{% assign gh_repos = site.data.repositories.github_repos %}

<div class="pf-page">
  <header class="pf-header">
    <div class="pf-header-top">
      <div>
        <span class="pf-kicker">OPEN SOURCE &middot; {{ gh_repos | size }} REPOSITORIES</span>
        <h1 class="pf-title">Repositories</h1>
        <p class="pf-subtitle">
          Open-source codebases, research implementations, and engineering experiments on GitHub.
        </p>
      </div>
      {% if gh_users and gh_users.size > 0 %}
        <a
          href="https://github.com/{{ gh_users[0] }}"
          target="_blank"
          rel="noopener noreferrer"
          class="pf-gh-cta"
        >
          <i class="fa-brands fa-github"></i> @{{ gh_users[0] }} <i class="fa-solid fa-arrow-up-right-from-square fa-xs"></i>
        </a>
      {% endif %}
    </div>
  </header>

  {% if gh_users %}
    <section class="pf-repo-section">
      <div class="pf-section-bar">
        <h2 class="pf-section-label">GitHub Profile</h2>
      </div>
      <div class="pf-user-cards">
        {% for user in gh_users %}
          <div class="pf-user-card-wrap">
            {% include repository/repo_user.liquid username=user %}
          </div>
        {% endfor %}
      </div>
    </section>
  {% endif %}

  {% if gh_repos %}
    <section class="pf-repo-section">
      <div class="pf-section-bar">
        <h2 class="pf-section-label">Pinned Repositories <span class="pf-inline-count">{{ gh_repos | size }}</span></h2>
        <label class="pf-search" aria-label="Filter repositories">
          <i class="fa-solid fa-magnifying-glass"></i>
          <input type="search" id="pf-repo-search" placeholder="Filter repositories..." autocomplete="off">
        </label>
      </div>

      <div class="pf-repo-grid" id="pf-repo-grid">
        {% for repo in gh_repos %}
          <div class="pf-repo-item" data-pf-repo="{{ repo | downcase | escape }}">
            {% include repository/repo.liquid repository=repo %}
          </div>
        {% endfor %}
      </div>

      <p class="pf-empty" id="pf-repo-empty" style="display: none;">
        No repositories match that filter.
      </p>
    </section>
  {% endif %}
</div>

<script>
  document.addEventListener("DOMContentLoaded", () => {
    const input = document.getElementById("pf-repo-search");
    const items = Array.from(document.querySelectorAll(".pf-repo-item"));
    const empty = document.getElementById("pf-repo-empty");
    if (!input) return;

    input.addEventListener("input", () => {
      const q = (input.value || "").trim().toLowerCase();
      let shown = 0;
      items.forEach((el) => {
        const hay = el.getAttribute("data-pf-repo") || "";
        const match = !q || hay.includes(q);
        el.style.display = match ? "" : "none";
        if (match) shown += 1;
      });
      empty.style.display = shown === 0 ? "block" : "none";
    });
  });
</script>
