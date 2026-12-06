---
layout: default
title: Quest
permalink: /others/
description: A peek into my life experiences
nav: true
nav_order: 6
---

<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,500;0,700;1,400;1,600&family=Space+Grotesk:wght@400;500;600;700&display=swap" rel="stylesheet">

{% assign q = site.data.quest %}
{% assign total_photos = q.gallery | size %}
{% assign hero_first = q.hero_photos[0].file | prepend: 'assets/img/others/' | relative_url %}

<div class="qx-page">
  <!-- 1. FULL-BLEED CINEMATIC HERO WITH INTERACTIVE BACKDROP SWITCHER -->
  <section class="qx-hero qx-fullbleed" id="qx-hero">
    <div class="qx-hero-bg" id="qx-hero-bg" style="background-image: url('{{ hero_first }}');"></div>
    <div class="qx-hero-vignette"></div>

    <div class="qx-hero-inner">
      <div class="qx-hero-copy">
        <div class="qx-badge-pill">
          <span class="qx-pulse-dot"></span>
          VISUAL JOURNAL &middot; {{ total_photos }} CAPTURED MOMENTS
        </div>
        <h1 class="qx-hero-title">
          Life in <em>Motion.</em>
        </h1>
        <p class="qx-hero-lead">
          Conversations with strangers across cities, a five-decade family legacy reimagined with data, and quiet moments captured through my lens.
        </p>
        <div class="qx-hero-actions">
          <a href="#qx-exhibition" class="qx-btn-primary">
            Explore Exhibition <i class="fa-solid fa-arrow-down"></i>
          </a>
          <a href="#qx-chapters" class="qx-btn-glass">
            Read the Stories
          </a>
        </div>
      </div>

      <!-- Interactive Backdrop Switcher Dock -->
      <div class="qx-hero-dock" aria-label="Switch hero backdrop">
        <span class="qx-dock-label">SCENE</span>
        <div class="qx-dock-thumbs">
          {% for hp in q.hero_photos limit: 3 %}
            {% assign hp_url = hp.file | prepend: 'assets/img/others/' | relative_url %}
            <button
              type="button"
              class="qx-dock-btn{% if forloop.first %} is-active{% endif %}"
              data-qx-hero-src="{{ hp_url }}"
              aria-label="Set hero scene {{ forloop.index }}"
            >
              <img src="{{ hp_url }}" alt="{{ hp.alt }}">
            </button>
          {% endfor %}
        </div>
      </div>
    </div>
  </section>

  <!-- 2. CHAPTER I: OVERLAPPING DUAL-PHOTO STORYTELLING -->
  <section id="qx-chapters" class="qx-chapter qx-reveal">
    <div class="qx-chapter-grid">
      <div class="qx-photo-stack">
        <div class="qx-stack-main" data-qx-open-src="{{ 'assets/img/others/IMG-20240127-WA0008.jpg' | relative_url }}">
          <img src="{{ 'assets/img/others/IMG-20240127-WA0008.jpg' | relative_url }}" alt="Travel perspective" loading="eager">
        </div>
        <div class="qx-stack-float" data-qx-open-src="{{ 'assets/img/others/IMG-20240127-WA0018.jpg' | relative_url }}">
          <img src="{{ 'assets/img/others/IMG-20240127-WA0018.jpg' | relative_url }}" alt="Golden hour frame" loading="eager">
        </div>
      </div>

      <div class="qx-chapter-text">
        <span class="qx-overline">CHAPTER I &middot; PERSPECTIVES</span>
        <h2 class="qx-chapter-title">Seeing the World Through <em>Different Eyes</em></h2>
        <blockquote class="qx-pullquote">
          &ldquo;The difference in perception of reality among different people is the most fascinating thing.&rdquo;
        </blockquote>
        <p>
          My journey through this life has been unique due to my diverse interests and passion. I love exploring the world through the eyes of people from different backgrounds &mdash; spending time with strangers in new cities during my travels and listening to their stories.
        </p>
        <p>
          Those unscripted encounters taught me to examine every situation with greater depth and empathy, giving me a positive outlook even in times of despair.
        </p>
      </div>
    </div>
  </section>

  <!-- 3. CHAPTER II: FULL-BLEED DARK SHOWCASE BAND ("MAKE FRESH, SELL FRESH") -->
  <section class="qx-dark-showcase qx-fullbleed qx-reveal">
    <div class="qx-dark-glow" aria-hidden="true"></div>
    <div class="qx-dark-inner">
      <div class="qx-dark-header">
        <span class="qx-overline qx-overline-light">CHAPTER II &middot; ENTREPRENEURSHIP &amp; DATA</span>
        <h2 class="qx-slogan-display">
          &ldquo;Make Fresh. <span>Sell Fresh.</span>&rdquo;
        </h2>
      </div>

      <div class="qx-dark-grid">
        <div class="qx-dark-story">
          <p>
            The challenges posed by the COVID pandemic became an unexpected opportunity to tap into my entrepreneurial spirit. Stepping into the shoes of my family&rsquo;s business &mdash; thriving for five decades &mdash; meant honoring the trust of my father&rsquo;s loyal customers while adapting fast.
          </p>
          <p>
            Leveraging data analysis, I examined sales records from the past two years to pinpoint our highest-demand products, redesigned our packaging around freshness and quality, and united the team around a crisp standard. The result: stronger feedback from both customers and our team.
          </p>
        </div>

        <div class="qx-kpi-grid">
          <div class="qx-kpi-card">
            <span class="qx-kpi-num">50+</span>
            <span class="qx-kpi-label">Years of Family Legacy</span>
          </div>
          <div class="qx-kpi-card">
            <span class="qx-kpi-num">24 mo</span>
            <span class="qx-kpi-label">Sales Data Analyzed</span>
          </div>
          <div class="qx-kpi-card qx-kpi-wide">
            <span class="qx-kpi-num">100%</span>
            <span class="qx-kpi-label">Freshness-First Packaging &amp; Operations Pivot</span>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- 4. CURATED PHOTO EXHIBITION (WIDE BREAKOUT MASONRY + FILTERS + LIGHTBOX) -->
  <section id="qx-exhibition" class="qx-exhibition qx-reveal">
    <div class="qx-ex-head">
      <div>
        <span class="qx-overline">CURATED GALLERY &middot; POWERED BY _data/quest.yml</span>
        <h2 class="qx-ex-title">Memories in <em>Pixels</em></h2>
      </div>

      <div class="qx-ex-controls">
        <div class="qx-filter-bar" role="group" aria-label="Filter exhibition">
          {% for cat in q.categories %}
            <button
              type="button"
              class="qx-filter-pill{% if forloop.first %} is-active{% endif %}"
              data-qx-filter="{{ cat.id }}"
            >
              {{ cat.label }}
            </button>
          {% endfor %}
        </div>

        <div class="qx-mode-switch" role="group" aria-label="Switch layout">
          <button type="button" class="qx-mode-btn is-active" data-qx-mode="masonry" title="Masonry Exhibition" aria-label="Masonry view">
            <i class="fa-solid fa-grip-vertical"></i>
          </button>
          <button type="button" class="qx-mode-btn" data-qx-mode="grid" title="Clean Grid" aria-label="Grid view">
            <i class="fa-solid fa-table-cells"></i>
          </button>
        </div>
      </div>
    </div>

    <div class="qx-masonry-wrap qx-mode-masonry" id="qx-gallery">
      {% for item in q.gallery %}
        {% assign img_url = item.file | prepend: 'assets/img/others/' | relative_url %}
        <figure
          class="qx-tile"
          data-qx-cat="{{ item.category | default: 'moments' }}"
          data-qx-featured="{% if item.featured %}true{% else %}false{% endif %}"
          data-qx-src="{{ img_url }}"
          data-qx-caption="{{ item.caption | default: '' | escape }}"
          tabindex="0"
          role="button"
          aria-label="Inspect {{ item.caption | default: 'photo' }}"
        >
          <img src="{{ img_url }}" alt="{{ item.caption | default: 'Captured moment' }}" loading="lazy">
          <figcaption class="qx-tile-glass">
            <span class="qx-tile-cap">{{ item.caption }}</span>
            <span class="qx-tile-tag">{{ item.category }}</span>
          </figcaption>
        </figure>
      {% endfor %}
    </div>
  </section>

  <!-- 5. BEYOND THE SCREEN: 3 RICH VISUAL CARDS -->
  <section class="qx-rituals qx-reveal">
    <div class="qx-rituals-head">
      <span class="qx-overline">CREATIVE RITUALS</span>
      <h2 class="qx-ex-title">Beyond the <em>Screen</em></h2>
    </div>

    <div class="qx-ritual-grid">
      <div class="qx-ritual-card qx-ritual-paint">
        <div class="qx-ritual-icon"><i class="fa-solid fa-palette"></i></div>
        <h3>Painting</h3>
        <p>Working slowly with pigment, light, and texture &mdash; a quiet creative counterbalance to fast-moving AI systems.</p>
      </div>

      <div class="qx-ritual-card qx-ritual-cook">
        <div class="qx-ritual-icon"><i class="fa-solid fa-fire-burner"></i></div>
        <h3>Cooking &amp; Baking</h3>
        <p>Mindfulness in the rhythm of flavors, experimentation, and sharing something warm straight out of the oven.</p>
      </div>

      <div class="qx-ritual-card qx-ritual-books">
        <div class="qx-ritual-icon"><i class="fa-solid fa-book-open"></i></div>
        <h3>Reads &amp; Codebook</h3>
        <p>
          Explore Kannada classics &amp; thrillers on <a href="{{ '/books/' | relative_url }}">My Reads &rarr;</a> or dive into my structured notes at
          <a href="https://anirudh-docs.gitbook.io/scrape-codebook" target="_blank" rel="noopener noreferrer">Scrape Codebook &rarr;</a>
        </p>
      </div>
    </div>
  </section>
</div>

<!-- CINEMA-GRADE LIGHTBOX WITH THUMBNAIL RAIL -->
<div class="qx-lightbox" id="qx-lightbox" aria-hidden="true" role="dialog" aria-label="Photo exhibition viewer">
  <button type="button" class="qx-lb-close" id="qx-lb-close" aria-label="Close viewer">
    <i class="fa-solid fa-xmark"></i>
  </button>
  <button type="button" class="qx-lb-arrow qx-lb-prev" id="qx-lb-prev" aria-label="Previous photo">
    <i class="fa-solid fa-chevron-left"></i>
  </button>
  <div class="qx-lb-main">
    <img id="qx-lb-img" src="" alt="">
    <div class="qx-lb-meta">
      <span id="qx-lb-cap"></span>
      <span id="qx-lb-count"></span>
    </div>
  </div>
  <button type="button" class="qx-lb-arrow qx-lb-next" id="qx-lb-next" aria-label="Next photo">
    <i class="fa-solid fa-chevron-right"></i>
  </button>
</div>

<script>
  document.addEventListener("DOMContentLoaded", () => {
    // 1. Interactive Hero Scene Switcher
    const heroBg = document.getElementById("qx-hero-bg");
    const dockBtns = document.querySelectorAll(".qx-dock-btn");
    dockBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const src = btn.getAttribute("data-qx-hero-src");
        dockBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
        heroBg.style.opacity = "0.25";
        setTimeout(() => {
          heroBg.style.backgroundImage = `url('${src}')`;
          heroBg.style.opacity = "1";
        }, 180);
      });
    });

    // 2. Scroll Reveal Animations
    const reveals = document.querySelectorAll(".qx-reveal");
    if ("IntersectionObserver" in window) {
      const io = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              entry.target.classList.add("is-visible");
              io.unobserve(entry.target);
            }
          });
        },
        { threshold: 0.08 }
      );
      reveals.forEach((el) => io.observe(el));
    } else {
      reveals.forEach((el) => el.classList.add("is-visible"));
    }

    // 3. Filterable Gallery + Layout Mode Switcher
    const gallery = document.getElementById("qx-gallery");
    const tiles = Array.from(document.querySelectorAll(".qx-tile"));
    const filterPills = document.querySelectorAll(".qx-filter-pill");
    const modeBtns = document.querySelectorAll(".qx-mode-btn");

    filterPills.forEach((pill) => {
      pill.addEventListener("click", () => {
        const filter = pill.getAttribute("data-qx-filter");
        filterPills.forEach((p) => p.classList.toggle("is-active", p === pill));
        tiles.forEach((tile) => {
          const cat = tile.getAttribute("data-qx-cat");
          const feat = tile.getAttribute("data-qx-featured") === "true";
          const show = filter === "all" || (filter === "featured" ? feat : cat === filter);
          tile.style.display = show ? "" : "none";
        });
      });
    });

    modeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.getAttribute("data-qx-mode");
        modeBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
        gallery.classList.toggle("qx-mode-masonry", mode === "masonry");
        gallery.classList.toggle("qx-mode-grid", mode === "grid");
      });
    });

    // 4. Cinema Lightbox
    const lb = document.getElementById("qx-lightbox");
    const lbImg = document.getElementById("qx-lb-img");
    const lbCap = document.getElementById("qx-lb-cap");
    const lbCount = document.getElementById("qx-lb-count");
    let visibleTiles = [];
    let activeIdx = 0;

    function showSlide(idx) {
      if (!visibleTiles.length) return;
      activeIdx = (idx + visibleTiles.length) % visibleTiles.length;
      const t = visibleTiles[activeIdx];
      lbImg.src = t.getAttribute("data-qx-src");
      lbImg.alt = t.getAttribute("data-qx-caption") || "Photo";
      lbCap.textContent = t.getAttribute("data-qx-caption") || "";
      lbCount.textContent = `${activeIdx + 1} / ${visibleTiles.length}`;
    }

    function openLightbox(tile) {
      visibleTiles = tiles.filter((t) => t.style.display !== "none");
      const idx = visibleTiles.indexOf(tile);
      showSlide(idx >= 0 ? idx : 0);
      lb.classList.add("is-open");
      lb.setAttribute("aria-hidden", "false");
      document.body.style.overflow = "hidden";
    }

    function closeLightbox() {
      lb.classList.remove("is-open");
      lb.setAttribute("aria-hidden", "true");
      document.body.style.overflow = "";
    }

    tiles.forEach((tile) => {
      tile.addEventListener("click", () => openLightbox(tile));
      tile.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openLightbox(tile);
        }
      });
    });

    document.querySelectorAll("[data-qx-open-src]").forEach((el) => {
      el.addEventListener("click", () => {
        const src = el.getAttribute("data-qx-open-src");
        const match = tiles.find((t) => t.getAttribute("data-qx-src") === src);
        if (match) {
          match.style.display = "";
          openLightbox(match);
        }
      });
    });

    document.getElementById("qx-lb-close").addEventListener("click", closeLightbox);
    document.getElementById("qx-lb-prev").addEventListener("click", () => showSlide(activeIdx - 1));
    document.getElementById("qx-lb-next").addEventListener("click", () => showSlide(activeIdx + 1));
    lb.addEventListener("click", (e) => {
      if (e.target === lb) closeLightbox();
    });
    document.addEventListener("keydown", (e) => {
      if (!lb.classList.contains("is-open")) return;
      if (e.key === "Escape") closeLightbox();
      if (e.key === "ArrowLeft") showSlide(activeIdx - 1);
      if (e.key === "ArrowRight") showSlide(activeIdx + 1);
    });
  });
</script>
