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
<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,500;0,600;1,400;1,500&family=Inter:wght@300;400;500&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">

{% assign q = site.data.quest %}
{% assign total_photos = q.gallery | size %}
{% assign travel_photos = q.gallery | where: "category", "travels" %}
{% assign moment_photos = q.gallery | where: "category", "moments" %}

<div class="qm-page">
  <!-- 1. FULL-BLEED ATMOSPHERIC MONOGRAPH MASTHEAD -->
  <header class="qm-masthead qm-bleed-band" style="--qm-bg: url('{{ 'assets/img/others/IMG-20240127-WA0018.jpg' | relative_url }}');">
    <div class="qm-band-backdrop" aria-hidden="true"></div>
    <div class="qm-band-inner">
      <div class="qm-meta-bar">
        <span>MONOGRAPH NO. 01</span>
        <span>LIFE BEYOND ENGINEERING</span>
        <span>{{ total_photos }} PLATES</span>
      </div>

      <div class="qm-title-block">
        <h1 class="qm-title">Quest</h1>
        <p class="qm-epigraph">
          On wandering unfamiliar streets, honoring a five-decade craft, and keeping quiet moments in light.
        </p>
      </div>

      <nav class="qm-index-links" aria-label="Page sections">
        <a href="#qm-essays">I. Essays</a>
        <span class="qm-sep">/</span>
        <a href="#qm-plates">II. Plates ({{ total_photos }})</a>
        <span class="qm-sep">/</span>
        <a href="#qm-colophon">III. Off the Clock</a>
      </nav>
    </div>
  </header>

  <!-- 2. EDITORIAL DIPTYCH SPREAD -->
  <section class="qm-diptych" aria-label="Featured photographs">
    <figure class="qm-dip-frame qm-dip-wide" data-qm-open-src="{{ 'assets/img/others/IMG-20240127-WA0008.jpg' | relative_url }}">
      <div class="qm-dip-img">
        <img src="{{ 'assets/img/others/IMG-20240127-WA0008.jpg' | relative_url }}" alt="City street moment" loading="eager">
      </div>
      <figcaption>
        <span class="qm-fig-num">FIG. 01</span>
        <span>Light &amp; perspective &mdash; cities in passing</span>
      </figcaption>
    </figure>

    <figure class="qm-dip-frame qm-dip-tall" data-qm-open-src="{{ 'assets/img/others/IMG-20240127-WA0018.jpg' | relative_url }}">
      <div class="qm-dip-img">
        <img src="{{ 'assets/img/others/IMG-20240127-WA0018.jpg' | relative_url }}" alt="Golden hour moment" loading="eager">
      </div>
      <figcaption>
        <span class="qm-fig-num">FIG. 02</span>
        <span>Golden hour &mdash; stillness before dusk</span>
      </figcaption>
    </figure>
  </section>

  <!-- 3. ESSAY I: PERSPECTIVES -->
  <section id="qm-essays" class="qm-essays">
    <div class="qm-essay-row">
      <div class="qm-essay-aside">
        <span class="qm-numeral">I.</span>
        <h2 class="qm-essay-title">Perspectives</h2>
        <p class="qm-margin-quote">
          &ldquo;The difference in perception of reality among different people is the most fascinating thing.&rdquo;
        </p>
      </div>
      <div class="qm-essay-body">
        <p class="qm-dropcap">
          My journey through this life has been unique due to my diverse interests and passion. I love exploring the world through the eyes of people from different backgrounds. I enjoy spending time with strangers in the city during my travels and exploring the world in their eyes.
        </p>
        <p>
          This has encouraged me to look at a situation with different perspectives and depth. Realizing how differently each of us interprets the same moment helped me carry a calm, positive outlook even in times of despair.
        </p>
      </div>
    </div>
  </section>

  <!-- FULL-BLEED ROLLING REEL I · TRAVELS -->
  <section class="qm-reel-band qm-bleed-band" aria-label="Rolling travel photographs">
    <div class="qm-reel">
      <div class="qm-reel-track qm-reel-left">
        {% for item in travel_photos %}
          {% assign img_url = item.file | prepend: 'assets/img/others/' | relative_url %}
          <figure class="qm-reel-card" data-qm-open-src="{{ img_url }}">
            <div class="qm-reel-img">
              <img src="{{ img_url }}" alt="{{ item.caption | default: 'Travel moment' }}" loading="lazy">
            </div>
            <figcaption>{{ item.caption }}</figcaption>
          </figure>
        {% endfor %}
        {% for item in travel_photos %}
          {% assign img_url = item.file | prepend: 'assets/img/others/' | relative_url %}
          <figure class="qm-reel-card" data-qm-open-src="{{ img_url }}" aria-hidden="true">
            <div class="qm-reel-img">
              <img src="{{ img_url }}" alt="" loading="lazy">
            </div>
            <figcaption>{{ item.caption }}</figcaption>
          </figure>
        {% endfor %}
      </div>
    </div>
    <div class="qm-reel-caption">REEL I &middot; TRAVELS &middot; HOVER TO PAUSE &middot; CLICK ANY FRAME TO VIEW</div>
  </section>

  <!-- 4. FULL-BLEED ATMOSPHERIC CHAPTER II: MAKE FRESH, SELL FRESH -->
  <section class="qm-scenic-chapter qm-bleed-band" style="--qm-bg: url('{{ 'assets/img/others/IMG-20240127-WA0002.jpg' | relative_url }}');">
    <div class="qm-band-backdrop" aria-hidden="true"></div>
    <svg class="qm-arc-ornament" viewBox="0 0 360 360" fill="none" aria-hidden="true">
      <circle cx="180" cy="180" r="165" stroke="currentColor" stroke-width="0.7" stroke-dasharray="3 6" opacity="0.35"/>
      <circle cx="180" cy="180" r="118" stroke="currentColor" stroke-width="0.8" opacity="0.28"/>
      <circle cx="180" cy="180" r="72" stroke="currentColor" stroke-width="0.6" stroke-dasharray="2 5" opacity="0.24"/>
      <circle cx="298" cy="180" r="3" fill="currentColor" opacity="0.75"/>
    </svg>
    <div class="qm-band-inner">
      <div class="qm-essay-row qm-on-dark">
        <div class="qm-essay-aside">
          <span class="qm-numeral">II.</span>
          <h2 class="qm-essay-title">Make Fresh,<br>Sell Fresh</h2>
          <div class="qm-ledger">
            <div><span>LEGACY</span><strong>50+ Years</strong></div>
            <div><span>ANALYSIS</span><strong>2 Yrs Sales Data</strong></div>
            <div><span>FOCUS</span><strong>New Packaging</strong></div>
          </div>
        </div>
        <div class="qm-essay-body">
          <p class="qm-dropcap">
            The challenges posed by the COVID pandemic became an unexpected opportunity to tap into my entrepreneurial spirit. Stepping into the shoes of my family&rsquo;s business, which has thrived for five decades, was no small feat &mdash; especially while navigating the expectations of my father&rsquo;s loyal customers.
          </p>
          <p>
            I realized that success seldom comes easily, yet it is possible to move past obstacles and learn from them with the right attitude. Leveraging data analysis, I examined two years of sales records to identify our most popular products. Centered on freshness and quality, I coined the slogan <em>&ldquo;Make Fresh, Sell Fresh&rdquo;</em> and introduced new packaging techniques &mdash; earning stronger feedback from both customers and our team.
          </p>
        </div>
      </div>
    </div>
  </section>

  <!-- 5. CURATED PLATES GALLERY (DATA-DRIVEN FROM _data/quest.yml) -->
  <section id="qm-plates" class="qm-plates">
    <div class="qm-plates-head">
      <div>
        <span class="qm-kicker">EXHIBITION &middot; MEMORIES IN PIXELS</span>
        <h2 class="qm-section-heading">Selected Plates</h2>
      </div>

      <div class="qm-toolbar">
        <div class="qm-filters" role="tablist" aria-label="Filter photographs">
          <button type="button" role="tab" aria-selected="true" class="qm-filter is-active" data-qm-filter="featured">Highlights</button>
          <button type="button" role="tab" aria-selected="false" class="qm-filter" data-qm-filter="all">All ({{ total_photos }})</button>
          <button type="button" role="tab" aria-selected="false" class="qm-filter" data-qm-filter="travels">Travels</button>
          <button type="button" role="tab" aria-selected="false" class="qm-filter" data-qm-filter="moments">Moments</button>
        </div>

        <div class="qm-layout-switch" role="group" aria-label="Gallery layout">
          <button type="button" class="qm-switch-btn is-active" data-qm-layout="masonry" title="Masonry">Masonry</button>
          <span class="qm-sep">&middot;</span>
          <button type="button" class="qm-switch-btn" data-qm-layout="grid" title="Uniform Grid">Grid</button>
        </div>
      </div>
    </div>

    <div class="qm-gallery qm-masonry" id="qm-gallery">
      {% for item in q.gallery %}
        {% assign img_url = item.file | prepend: 'assets/img/others/' | relative_url %}
        <figure
          class="qm-plate"
          data-qm-cat="{{ item.category | default: 'moments' }}"
          data-qm-featured="{% if item.featured %}true{% else %}false{% endif %}"
          data-qm-src="{{ img_url }}"
          data-qm-caption="{{ item.caption | default: '' | escape }}"
          data-qm-plate="PLATE {% if forloop.index < 10 %}0{% endif %}{{ forloop.index }}"
          {% unless item.featured %}style="display: none"{% endunless %}
          tabindex="0"
          role="button"
          aria-label="View Plate {{ forloop.index }}: {{ item.caption | default: 'Photograph' }}"
        >
          <div class="qm-plate-frame">
            <img src="{{ img_url }}" alt="{{ item.caption | default: 'Captured moment' }}" loading="lazy">
          </div>
          <figcaption class="qm-plate-meta">
            <span class="qm-plate-num">{% if forloop.index < 10 %}0{% endif %}{{ forloop.index }}</span>
            <span class="qm-plate-cap">{{ item.caption }}</span>
          </figcaption>
        </figure>
      {% endfor %}
    </div>
  </section>

  <!-- FULL-BLEED ROLLING REEL II · MOMENTS -->
  <section class="qm-reel-band qm-bleed-band" aria-label="Rolling moments photographs">
    <div class="qm-reel">
      <div class="qm-reel-track qm-reel-right">
        {% for item in moment_photos %}
          {% assign img_url = item.file | prepend: 'assets/img/others/' | relative_url %}
          <figure class="qm-reel-card" data-qm-open-src="{{ img_url }}">
            <div class="qm-reel-img">
              <img src="{{ img_url }}" alt="{{ item.caption | default: 'Moment' }}" loading="lazy">
            </div>
            <figcaption>{{ item.caption }}</figcaption>
          </figure>
        {% endfor %}
        {% for item in moment_photos %}
          {% assign img_url = item.file | prepend: 'assets/img/others/' | relative_url %}
          <figure class="qm-reel-card" data-qm-open-src="{{ img_url }}" aria-hidden="true">
            <div class="qm-reel-img">
              <img src="{{ img_url }}" alt="" loading="lazy">
            </div>
            <figcaption>{{ item.caption }}</figcaption>
          </figure>
        {% endfor %}
      </div>
    </div>
    <div class="qm-reel-caption">REEL II &middot; MOMENTS &middot; HOVER TO PAUSE &middot; CLICK ANY FRAME TO VIEW</div>
  </section>

  <!-- 6. FULL-BLEED DUSK LANDSCAPE COLOPHON ("OFF THE CLOCK") -->
  <section id="qm-colophon" class="qm-colophon qm-bleed-band" style="--qm-bg: url('{{ 'assets/img/others/IMG-20240127-WA0018.jpg' | relative_url }}');">
    <div class="qm-band-backdrop qm-dusk-backdrop" aria-hidden="true"></div>
    <div class="qm-band-inner qm-on-dark">
      <div class="qm-colophon-head">
        <span class="qm-kicker">III. OFF THE CLOCK</span>
        <h2 class="qm-section-heading">Quiet Rituals</h2>
        <p class="qm-colophon-lead">
          The slower crafts that keep curiosity sharp &mdash; away from benchmarks, metrics, and screens.
        </p>
      </div>

      <div class="qm-ritual-cols">
        <div class="qm-ritual-col">
          <h3>Painting</h3>
          <p>Stepping away from screens to work slowly with color, light, and texture &mdash; a quiet exercise in patience.</p>
        </div>
        <div class="qm-ritual-col">
          <h3>Cooking &amp; Baking</h3>
          <p>Finding mindfulness in the craft of flavors, careful timing, and sharing something warm with people I care about.</p>
        </div>
        <div class="qm-ritual-col">
          <h3>Reads &amp; Notes</h3>
          <p>
            Browse Kannada classics &amp; thrillers on <a href="{{ '/books/' | relative_url }}">My Reads &rarr;</a> or explore structured guides in my
            <a href="https://anirudh-docs.gitbook.io/scrape-codebook" target="_blank" rel="noopener noreferrer">Scrape Codebook &rarr;</a>
          </p>
        </div>
      </div>

      <div class="qm-signoff">
        <a href="{{ '/' | relative_url }}">&larr; Return to About</a>
      </div>
    </div>
  </section>
</div>

<!-- MINIMAL MUSEUM LIGHTBOX -->
<div class="qm-lightbox" id="qm-lightbox" aria-hidden="true" role="dialog" aria-label="Photograph viewer">
  <button type="button" class="qm-lb-close" id="qm-lb-close" aria-label="Close">&times;</button>
  <button type="button" class="qm-lb-nav qm-lb-prev" id="qm-lb-prev" aria-label="Previous">&larr;</button>
  <div class="qm-lb-stage">
    <img id="qm-lb-img" src="" alt="">
    <div class="qm-lb-caption-bar">
      <span id="qm-lb-plate"></span>
      <span id="qm-lb-caption"></span>
      <span id="qm-lb-count"></span>
    </div>
  </div>
  <button type="button" class="qm-lb-nav qm-lb-next" id="qm-lb-next" aria-label="Next">&rarr;</button>
</div>

<script>
  document.addEventListener("DOMContentLoaded", () => {
    const gallery = document.getElementById("qm-gallery");
    const plates = Array.from(document.querySelectorAll(".qm-plate"));
    const filterBtns = document.querySelectorAll(".qm-filter");
    const switchBtns = document.querySelectorAll(".qm-switch-btn");

    // Category filter
    filterBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const filter = btn.getAttribute("data-qm-filter");
        filterBtns.forEach((b) => {
          const active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-selected", active ? "true" : "false");
        });
        plates.forEach((plate) => {
          const cat = plate.getAttribute("data-qm-cat");
          const feat = plate.getAttribute("data-qm-featured") === "true";
          const show = filter === "all" || (filter === "featured" ? feat : cat === filter);
          plate.style.display = show ? "" : "none";
        });
      });
    });

    // Layout switcher (Masonry vs Grid)
    switchBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const layout = btn.getAttribute("data-qm-layout");
        switchBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
        gallery.classList.toggle("qm-masonry", layout === "masonry");
        gallery.classList.toggle("qm-grid", layout === "grid");
      });
    });

    // Museum Lightbox
    const lb = document.getElementById("qm-lightbox");
    const lbImg = document.getElementById("qm-lb-img");
    const lbPlate = document.getElementById("qm-lb-plate");
    const lbCap = document.getElementById("qm-lb-caption");
    const lbCount = document.getElementById("qm-lb-count");
    let visible = [];
    let idx = 0;

    function render(nextIdx) {
      if (!visible.length) return;
      idx = (nextIdx + visible.length) % visible.length;
      const p = visible[idx];
      lbImg.src = p.getAttribute("data-qm-src");
      lbImg.alt = p.getAttribute("data-qm-caption") || "Photograph";
      lbPlate.textContent = p.getAttribute("data-qm-plate") || "";
      lbCap.textContent = p.getAttribute("data-qm-caption") || "";
      lbCount.textContent = `${idx + 1} / ${visible.length}`;
    }

    function open(plate) {
      visible = plates.filter((p) => p.style.display !== "none");
      const i = visible.indexOf(plate);
      render(i >= 0 ? i : 0);
      lb.classList.add("is-open");
      lb.setAttribute("aria-hidden", "false");
      document.body.style.overflow = "hidden";
    }

    function close() {
      lb.classList.remove("is-open");
      lb.setAttribute("aria-hidden", "true");
      document.body.style.overflow = "";
    }

    plates.forEach((plate) => {
      plate.addEventListener("click", () => open(plate));
      plate.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          open(plate);
        }
      });
    });

    document.querySelectorAll("[data-qm-open-src]").forEach((el) => {
      el.addEventListener("click", () => {
        const src = el.getAttribute("data-qm-open-src");
        const match = plates.find((p) => p.getAttribute("data-qm-src") === src);
        if (match) {
          visible = plates;
          render(plates.indexOf(match));
          lb.classList.add("is-open");
          lb.setAttribute("aria-hidden", "false");
          document.body.style.overflow = "hidden";
        }
      });
    });

    document.getElementById("qm-lb-close").addEventListener("click", close);
    document.getElementById("qm-lb-prev").addEventListener("click", () => render(idx - 1));
    document.getElementById("qm-lb-next").addEventListener("click", () => render(idx + 1));
    lb.addEventListener("click", (e) => {
      if (e.target === lb) close();
    });
    document.addEventListener("keydown", (e) => {
      if (!lb.classList.contains("is-open")) return;
      if (e.key === "Escape") close();
      if (e.key === "ArrowLeft") render(idx - 1);
      if (e.key === "ArrowRight") render(idx + 1);
    });
  });
</script>
