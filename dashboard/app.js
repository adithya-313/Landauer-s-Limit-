/*
  app.js: everything that moves or reacts in report.html.

  report_dashboard.py calculates all results. This file only draws them.

  How the motion works: nothing here runs on a fixed-length animation. Every moving thing has a
  Spring, which knows its position, its speed and where it wants to be. A new touch only changes
  the goal, so any movement can be caught, turned around or thrown at any moment.

  Order of this file: helpers, springs, dragging, then one function for each part of the page.
*/
(function () {
  "use strict";

  const data = JSON.parse(document.getElementById("data").textContent);
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const byId = (id) => document.getElementById(id);

  // ---------------------------------------------------------------- helpers

  function clamp(value, low, high) {
    return Math.min(high, Math.max(low, value));
  }

  /** Creates an element with a class and text. Text is never read as HTML, so data is safe. */
  function make(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function makeSvg(tag, attributes) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const name in attributes) element.setAttribute(name, attributes[name]);
    return element;
  }

  const wholeNumber = new Intl.NumberFormat("en", { maximumFractionDigits: 0 });

  /** Rounds to a number of digits that still means something: 0.055, 1.62, 18, 1,274. */
  function formatAmount(value) {
    if (value >= 100) return wholeNumber.format(value);
    return new Intl.NumberFormat("en", { maximumSignificantDigits: value < 1 ? 2 : 3 }).format(value);
  }

  function formatMoney(value) {
    return new Intl.NumberFormat("en-IN", {
      style: "currency", currency: data.currency, minimumFractionDigits: 2, maximumFractionDigits: 2,
    }).format(value);
  }

  function countUsers(users) {
    return users + (users === 1 ? " user" : " users");
  }

  /** Joins names as "A", "A and B" or "A, B and C". */
  function joinNames(names) {
    if (names.length < 2) return names.join("");
    return names.slice(0, -1).join(", ") + " and " + names[names.length - 1];
  }

  // ---------------------------------------------------------------- heat colors

  const knownEnergy = [];
  for (const run of data.runs) {
    for (const figures of [run.all, run.engineOnly]) {
      if (figures.joulesPerToken) knownEnergy.push(figures.joulesPerToken);
    }
  }
  const leastEnergy = Math.min(...knownEnergy);
  const mostEnergy = Math.max(...knownEnergy);
  const darkTheme = matchMedia("(prefers-color-scheme: dark)");
  // The dark page needs lighter versions of the same four colors to stay readable.
  const lightStops = [[15, 124, 138], [122, 170, 140], [240, 174, 60], [222, 75, 42]];
  const darkStops = [[53, 169, 182], [139, 190, 157], [245, 185, 78], [240, 101, 66]];

  /**
   * Turns energy per token into a color between teal (least) and ember (most).
   * The scale is logarithmic because the largest value is more than 50 times the smallest. On an
   * even scale, nearly every engine would look equally cold.
   */
  function heatColor(joules) {
    if (!joules) return "var(--ink-soft)";
    const heatStops = darkTheme.matches ? darkStops : lightStops;
    const range = Math.log(mostEnergy / leastEnergy) || 1;
    const position = clamp(Math.log(joules / leastEnergy) / range, 0, 1) * (heatStops.length - 1);
    const index = Math.min(Math.floor(position), heatStops.length - 2);
    const mix = position - index;
    const channels = heatStops[index].map(
      (from, i) => Math.round(from + (heatStops[index + 1][i] - from) * mix)
    );
    return `rgb(${channels.join(",")})`;
  }

  // ---------------------------------------------------------------- springs

  const active = new Set();
  let lastFrame = 0;

  /** Runs one frame for everything that is moving, and stops by itself when nothing is. */
  function runFrame(now) {
    // After a pause (such as a hidden tab) the gap can be seconds long. Limiting it prevents a jump.
    const seconds = Math.min((now - lastFrame) / 1000, 0.05);
    lastFrame = now;
    for (const item of [...active]) {
      if (!item.step(seconds)) active.delete(item);
    }
    if (active.size) requestAnimationFrame(runFrame);
  }

  function startMoving(item) {
    if (!active.size) {
      lastFrame = performance.now();
      requestAnimationFrame(runFrame);
    }
    active.add(item);
  }

  /**
   * One value that moves like a weight on a spring.
   *
   * response: roughly how many seconds it takes to get there. Lower is quicker.
   * damping:  1 settles without passing the goal. Below 1 passes it slightly and comes back,
   *           which is only used after a throw.
   * onChange: called with the new value on every frame.
   */
  class Spring {
    constructor(value, response, onChange) {
      this.value = value;
      this.goal = value;
      this.speed = 0;
      this.response = response;
      this.damping = 1;
      this.onChange = onChange;
    }

    /** Moves to goal, starting from the current position and speed. */
    to(goal, options = {}) {
      this.goal = goal;
      this.damping = options.damping || 1;
      if (options.speed !== undefined) this.speed = options.speed;
      if (reducedMotion.matches) this.set(goal);
      else startMoving(this);
    }

    /** Places the value at once. Used while a finger is holding it. */
    set(value) {
      active.delete(this);
      this.value = this.goal = value;
      this.speed = 0;
      this.onChange(value);
    }

    /** Moves forward in time. Returns false once it has come to rest. */
    step(seconds) {
      const stiffness = (2 * Math.PI / this.response) ** 2;
      const friction = 4 * Math.PI * this.damping / this.response;
      // Several small steps per frame stay accurate even when the screen is slow.
      const steps = Math.max(1, Math.ceil(seconds / 0.004));
      const dt = seconds / steps;
      for (let i = 0; i < steps; i++) {
        this.speed += (-stiffness * (this.value - this.goal) - friction * this.speed) * dt;
        this.value += this.speed * dt;
      }
      const size = Math.max(1, Math.abs(this.goal));
      if (Math.abs(this.value - this.goal) < 0.0004 * size && Math.abs(this.speed) < 0.004 * size) {
        this.value = this.goal;
        this.speed = 0;
        this.onChange(this.value);
        return false;
      }
      this.onChange(this.value);
      return true;
    }
  }

  // ---------------------------------------------------------------- dragging

  /** How far something released at this speed would still glide. Same formula iOS scrolling uses. */
  function glide(speed, rate = 0.998) {
    return speed / 1000 * rate / (1 - rate);
  }

  /** Beyond an edge, movement gets harder the further you pull, instead of stopping dead. */
  function resist(value, low, high, size) {
    const over = value < low ? value - low : value > high ? value - high : 0;
    if (!over) return value;
    const eased = over * size * 0.55 / (size + 0.55 * Math.abs(over));
    return (value < low ? low : high) + eased;
  }

  /**
   * Follows one finger or mouse on an element.
   *
   * handlers.start(event)            pressed
   * handlers.move(dx, dy, event)     moved this far since the press
   * handlers.end(vx, vy, moved)      let go, with the speed in pixels per second
   *
   * With axis "x", the drag only begins once the movement is clearly sideways. An up or down
   * movement is left to the browser, so the page can still be scrolled from there.
   */
  function onDrag(element, handlers, axis) {
    let pointer = null;
    let startX = 0;
    let startY = 0;
    let dragging = false;
    let history = [];

    element.addEventListener("pointerdown", (event) => {
      if (pointer !== null || event.button !== 0) return;
      pointer = event.pointerId;
      startX = event.clientX;
      startY = event.clientY;
      history = [[event.timeStamp, startX, startY]];
      dragging = !axis;
      if (dragging) {
        element.setPointerCapture(pointer);
        handlers.start(event);
      }
    });

    element.addEventListener("pointermove", (event) => {
      if (event.pointerId !== pointer) return;
      if (!dragging) {
        const across = Math.abs(event.clientX - startX);
        const along = Math.abs(event.clientY - startY);
        if (across < 6 || across < along) return;
        dragging = true;
        // Start counting from here, so the content does not jump by the distance already moved.
        startX = event.clientX;
        startY = event.clientY;
        element.setPointerCapture(pointer);
        handlers.start(event);
      }
      history.push([event.timeStamp, event.clientX, event.clientY]);
      while (history.length > 2 && event.timeStamp - history[0][0] > 90) history.shift();
      handlers.move(event.clientX - startX, event.clientY - startY, event);
    });

    function finish(event) {
      if (event.pointerId !== pointer) return;
      pointer = null;
      if (!dragging) return;
      dragging = false;
      const first = history[0];
      const last = history[history.length - 1];
      const seconds = (last[0] - first[0]) / 1000;
      // A finger that rested before letting go did not throw anything.
      const threw = seconds > 0 && event.timeStamp - last[0] < 60;
      const vx = threw ? (last[1] - first[1]) / seconds : 0;
      const vy = threw ? (last[2] - first[2]) / seconds : 0;
      handlers.end(vx, vy, Math.hypot(event.clientX - startX, event.clientY - startY) > 6);
    }
    element.addEventListener("pointerup", finish);
    element.addEventListener("pointercancel", finish);
  }

  /** Makes a button shrink slightly the moment it is touched and spring back when released. */
  function pressable(button) {
    const scale = new Spring(1, 0.22, (value) => { button.style.scale = value; });
    button.addEventListener("pointerdown", () => scale.to(0.94));
    for (const name of ["pointerup", "pointerleave", "pointercancel"]) {
      button.addEventListener(name, () => { if (scale.goal !== 1) scale.to(1, { damping: 0.7 }); });
    }
  }

  /** Calls change(step) for arrow keys, and change(±Infinity) for Home and End. */
  function onArrowKeys(element, change) {
    const steps = {
      ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1, Home: -Infinity, End: Infinity,
    };
    element.addEventListener("keydown", (event) => {
      if (!(event.key in steps)) return;
      event.preventDefault();
      change(steps[event.key]);
    });
  }

  /** Small vibration where the browser supports it (Android). iPhones ignore it. */
  function tick() {
    if (navigator.vibrate && navigator.userActivation && navigator.userActivation.hasBeenActive) {
      navigator.vibrate(6);
    }
  }

  /**
   * Keeps a canvas sharp on every screen and redraws it when its size or the theme changes.
   * draw(context, width, height) works in normal page pixels.
   */
  function setUpCanvas(canvas, draw) {
    const context = canvas.getContext("2d");
    const view = { width: 0, height: 0, redraw };
    function redraw() {
      if (!view.width) return;
      context.clearRect(0, 0, view.width, view.height);
      draw(context, view.width, view.height);
    }
    new ResizeObserver(() => {
      const ratio = Math.min(devicePixelRatio || 1, 3);
      view.width = canvas.clientWidth;
      view.height = canvas.clientHeight;
      canvas.width = Math.round(view.width * ratio);
      canvas.height = Math.round(view.height * ratio);
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      redraw();
    }).observe(canvas);
    darkTheme.addEventListener("change", redraw);
    return view;
  }

  // ---------------------------------------------------------------- the race

  const FLIGHT_SECONDS = 1.4;   // replay time a dot needs to travel to the answered pile
  const REPLAY_RATE = 6;        // seconds of the benchmark shown per real second

  /** The race uses the highest number of users that at least two engines were tested with. */
  function chooseRaceRuns() {
    const replayable = data.runs.filter((run) => run.times);
    const loads = [...new Set(replayable.map((run) => run.users))].sort((a, b) => b - a);
    for (const users of loads) {
      const runs = replayable.filter((run) => run.users === users);
      if (runs.length >= 2) return runs.sort((a, b) => b.requests - a.requests).slice(0, 2);
    }
    return null;
  }

  /**
   * Prepares one engine's requests for drawing at any moment of the replay.
   *
   * slot: the seat a request takes while it waits. The lowest free seat is used, so the number of
   *       seats in use is the number of requests open at that moment.
   * rank: its place in the answered pile, by finish time.
   *
   * Both are fixed in advance. A dot's position then depends only on the time shown, which is why
   * the replay can be dragged backwards just as smoothly as forwards.
   */
  function prepareLane(run) {
    const requests = [];
    for (let i = 0; i < run.times.length; i += 2) {
      requests.push({ start: run.times[i] / 1000, end: run.times[i + 1] / 1000 });
    }
    const seatFreeAt = [];
    for (const request of requests) {
      let seat = seatFreeAt.findIndex((free) => free <= request.start);
      if (seat < 0) seat = seatFreeAt.length;
      seatFreeAt[seat] = request.end;
      request.slot = seat;
    }
    const byFinish = [...requests].sort((a, b) => a.end - b.end);
    byFinish.forEach((request, index) => { request.rank = index; });
    return { run, requests, ends: byFinish.map((request) => request.end), seats: seatFreeAt.length };
  }

  /** Number of values in a sorted list that are not larger than limit. */
  function countUpTo(sorted, limit) {
    let low = 0;
    let high = sorted.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (sorted[middle] <= limit) low = middle + 1;
      else high = middle;
    }
    return low;
  }

  function setUpRace() {
    const runs = chooseRaceRuns();
    if (!runs) return;
    byId("race").hidden = false;

    const lanes = runs.map(prepareLane);
    const lastFinish = Math.max(...runs.map((run) => run.seconds));
    const duration = lastFinish + FLIGHT_SECONDS;
    const mostRequests = Math.max(...runs.map((run) => run.requests));
    const mostSeats = Math.max(...lanes.map((lane) => lane.seats));

    // Each sentence gets its own line, so the two numbers sit under each other.
    byId("race-title").append(
      make("span", "", `${runs[0].name} answered ${wholeNumber.format(runs[0].requests)} questions. `),
      make("span", "", `${runs[1].name} answered ${wholeNumber.format(runs[1].requests)}.`)
    );
    byId("race-lead").textContent =
      `${runs[0].name} needed ${Math.round(runs[0].seconds)} seconds and ${runs[1].name} ` +
      `${Math.round(runs[1].seconds)}, each with ${countUsers(runs[0].users)} asking at once. ` +
      "Every dot is one real request, replayed from its recorded start and finish.";

    for (const lane of lanes) {
      const element = make("div", "lane");
      const head = make("div", "lane-head");
      lane.count = make("output", "", "0");
      lane.count.setAttribute("aria-live", "off");
      lane.status = make("span");
      head.append(make("strong", "", lane.run.name), lane.status, lane.count);
      lane.canvas = make("canvas");
      lane.canvas.setAttribute("role", "img");
      lane.canvas.setAttribute("aria-label",
        `${lane.run.name}: ${lane.run.requests} requests answered in ${Math.round(lane.run.seconds)} seconds`);
      element.append(head, lane.canvas);
      byId("lanes").append(element);
      lane.view = setUpCanvas(lane.canvas, (context, width, height) => drawLane(lane, context, width, height));
    }

    let time = 0;

    /** Both lanes use the same dot size, so the sizes of the two piles can be compared directly. */
    function layout(width, height) {
      let pitch = 14;
      let rows, waitingWidth;
      do {
        pitch -= 0.25;
        rows = Math.floor(height / pitch);
        waitingWidth = Math.ceil(mostSeats / rows) * pitch + Math.max(18, width * 0.035);
      } while (pitch > 2 && Math.ceil(mostRequests / rows) * pitch > width - waitingWidth);
      return { pitch, rows, waitingWidth };
    }

    function drawLane(lane, context, width, height) {
      const { pitch, rows, waitingWidth } = layout(width, height);
      const radius = pitch * 0.38;
      const place = (index, left) => [
        left + (Math.floor(index / rows) + 0.5) * pitch,
        (index % rows + 0.5) * pitch,
      ];
      const styles = getComputedStyle(document.documentElement);
      const color = lane.run.all.joulesPerToken
        ? heatColor(lane.run.all.joulesPerToken)
        : styles.getPropertyValue("--ink-soft");

      const answered = new Path2D();
      const waiting = new Path2D();
      for (const request of lane.requests) {
        if (request.start > time) break;
        const [waitX, waitY] = place(request.slot, 0);
        if (request.end > time) {
          const grow = clamp((time - request.start) / 0.5, 0.2, 1);
          waiting.moveTo(waitX + radius * grow, waitY);
          waiting.arc(waitX, waitY, radius * grow, 0, 7);
          continue;
        }
        const [x, y] = place(request.rank, waitingWidth);
        // Quick start and soft landing, like a spring that does not swing back.
        const travel = clamp((time - request.end) / FLIGHT_SECONDS, 0, 1);
        const eased = travel === 1 ? 1 : 1 - (1 + 7 * travel) * Math.exp(-7 * travel);
        const nowX = waitX + (x - waitX) * eased;
        const nowY = waitY + (y - waitY) * eased;
        answered.moveTo(nowX + radius, nowY);
        answered.arc(nowX, nowY, radius, 0, 7);
      }
      context.fillStyle = styles.getPropertyValue("--ink");
      context.globalAlpha = 0.34;
      context.fill(waiting);
      context.globalAlpha = 1;
      context.fillStyle = color;
      context.fill(answered);
    }

    // The timeline.
    const timeline = byId("timeline");
    const fill = timeline.querySelector(".fill");
    const thumb = timeline.querySelector(".thumb");
    const track = timeline.querySelector(".track");
    const clock = byId("clock");
    const playButton = byId("play");
    let trackWidth = 1;

    function show(newTime) {
      time = clamp(newTime, 0, duration);
      // Past either end the thumb still gives a little, but time does not.
      const shownPosition = newTime / duration * trackWidth;
      thumb.style.transform = `translate3d(${shownPosition}px,0,0)`;
      fill.style.transform = `scaleX(${time / duration})`;
      const seconds = Math.min(time, lastFinish);
      clock.textContent = `${seconds.toFixed(1)} s`;
      timeline.setAttribute("aria-valuenow", seconds.toFixed(1));
      timeline.setAttribute("aria-valuetext", `${Math.round(seconds)} seconds`);
      for (const lane of lanes) {
        const answered = countUpTo(lane.ends, time);
        lane.count.textContent = wholeNumber.format(answered);
        lane.status.textContent = time >= lane.run.seconds
          ? `finished at ${lane.run.seconds.toFixed(1)} s`
          : `${countUpTo(lane.starts, time) - answered} in progress`;
        lane.view.redraw();
      }
    }
    for (const lane of lanes) lane.starts = lane.requests.map((request) => request.start);

    timeline.setAttribute("aria-valuemin", "0");
    timeline.setAttribute("aria-valuemax", lastFinish.toFixed(1));
    for (const run of runs) {
      if (run.seconds < lastFinish) {
        const mark = make("i");
        mark.style.left = `${run.seconds / duration * 100}%`;
        mark.title = `${run.name} finished`;
        byId("marks").append(mark);
      }
    }

    const position = new Spring(0, 0.45, show);
    const thickness = new Spring(1, 0.25, (value) => { track.style.transform = `scaleY(${value})`; });

    /** Playback. Its rate is a spring too, so play and pause ease like a record player. */
    const player = {
      playing: false,
      rate: new Spring(0, 0.3, () => {}),
      step(seconds) {
        if (!this.playing && this.rate.value < 0.02) return false;
        position.value = Math.min(position.value + seconds * REPLAY_RATE * this.rate.value, duration);
        position.goal = position.value;
        show(position.value);
        if (position.value >= duration) this.stop(true);
        return this.playing || this.rate.value >= 0.02;
      },
      play() {
        active.delete(position);
        if (position.value >= duration - 0.01) position.set(0);
        this.playing = true;
        // With reduced motion, playing still works because the reader asked for it.
        if (reducedMotion.matches) this.rate.value = this.rate.goal = 1;
        else this.rate.to(1);
        startMoving(this);
        this.label();
      },
      stop(atOnce) {
        this.playing = false;
        if (atOnce) {
          active.delete(this);
          this.rate.set(0);
        } else this.rate.to(0);
        this.label();
      },
      label() {
        playButton.classList.toggle("playing", this.playing);
        playButton.setAttribute("aria-label", this.playing ? "Pause" : "Play");
      },
    };
    playButton.addEventListener("click", () => (player.playing ? player.stop() : player.play()));
    pressable(playButton);

    /** Shared by the timeline and the dots. secondsPerPixel says how fast time follows the finger. */
    function scrub(element, axis, jumpToFinger) {
      let grabbedAt = 0;
      const catchUp = new Spring(0, 0.22, () => follow());
      let finger = 0;
      function follow() {
        const wanted = grabbedAt + finger - catchUp.value;
        position.set(resist(wanted, 0, duration, duration * 0.35));
      }
      onDrag(element, {
        start(event) {
          player.stop(true);
          active.delete(position);
          finger = 0;
          grabbedAt = position.value;
          catchUp.set(0);
          if (jumpToFinger) {
            const pressed = (event.clientX - timeline.getBoundingClientRect().left) / trackWidth * duration;
            const nearThumb = Math.abs(pressed - position.value) / duration * trackWidth < 26;
            // Pressed away from the thumb: it runs to the finger instead of teleporting there.
            if (!nearThumb) {
              grabbedAt = pressed;
              catchUp.value = pressed - position.value;
              catchUp.to(0);
            }
          }
          thickness.to(2);
        },
        move(dx) {
          finger = dx / trackWidth * duration;
          follow();
        },
        end(vx) {
          active.delete(catchUp);
          thickness.to(1);
          const speed = vx / trackWidth * duration;
          const goal = clamp(position.value + catchUp.value + glide(speed, 0.996), 0, duration);
          position.to(goal, { speed });
        },
      }, axis);
    }
    scrub(timeline, null, true);
    scrub(byId("lanes"), "x", false);
    onArrowKeys(timeline, (step) => {
      player.stop(true);
      position.to(clamp(position.goal + (Number.isFinite(step) ? step * 5 : step), 0, duration));
    });

    new ResizeObserver(() => {
      trackWidth = timeline.clientWidth;
      show(position.value);
    }).observe(timeline);

    // Start once, when the reader can see it. With reduced motion, show the finished result.
    if (reducedMotion.matches) {
      position.set(duration);
    } else {
      const watcher = new IntersectionObserver((entries) => {
        if (entries[0].isIntersecting) {
          watcher.disconnect();
          if (position.value === 0 && !player.playing) player.play();
        }
      }, { threshold: 0.4 });
      watcher.observe(byId("lanes"));
    }
  }

  // ---------------------------------------------------------------- the dial

  const DIAL_SWEEP = 62;   // degrees between two neighboring settings

  function setUpEnergy() {
    const measured = data.runs.filter((run) => run.all.joulesPerToken);
    if (!measured.length) return;
    byId("energy").hidden = false;

    const loads = [...new Set(data.runs.map((run) => run.users))].sort((a, b) => a - b);
    const engines = [...new Set(data.runs.map((run) => run.engine))];
    const invalid = new Set(
      (data.quality ? data.quality.engines : []).filter((engine) => engine.invalid).map((engine) => engine.id)
    );
    const find = (engine, users) => data.runs.find((run) => run.engine === engine && run.users === users);
    let chosen = loads.length - 1;
    let engineOnly = false;

    writeEnergyLead(measured);
    byId("energy-note").textContent =
      "A longer, hotter bar means more energy for each token. The bar scale is the same at every setting. " +
      "Only the loads that were really measured can be chosen. Each successful request is counted as " +
      `${data.tokensPerRequest} tokens, ` +
      "and only GPU electricity is included.";

    // The switch needs the cache hits of every measured run.
    if (measured.some((run) => run.cacheHits === null)) byId("cache-switch-row").hidden = true;

    // One row per engine. Rows keep their element, so they can slide to a new place in the ranking.
    const ranking = byId("ranking");
    const rows = engines.map((engine) => {
      const element = make("div", "engine-row");
      element.setAttribute("role", "listitem");
      const line = make("div", "engine-line");
      const name = data.runs.find((run) => run.engine === engine).name;
      const value = make("output");
      line.append(make("strong", "", name), value);
      const bar = make("div", "engine-bar");
      const fill = make("i");
      bar.append(fill);
      const detail = make("p", "engine-detail");
      element.append(line, bar, detail);
      ranking.append(element);
      return {
        engine, name, element, value, fill, detail,
        y: new Spring(0, 0.42, (y) => { element.style.transform = `translate3d(0,${y}px,0)`; }),
        length: new Spring(0, 0.5, (share) => { fill.style.transform = `translate3d(${(share - 1) * 100}%,0,0)`; }),
        fade: new Spring(1, 0.3, (alpha) => { element.style.opacity = alpha; }),
      };
    });

    function describe(run, figures, engine) {
      if (invalid.has(engine)) return "Its answers were broken, so this is not a fair comparison.";
      const parts = [];
      if (figures.tokensPerSecond) parts.push(`${formatAmount(figures.tokensPerSecond)} tokens a second`);
      if (figures.costPerMillion !== null) parts.push(`${formatMoney(figures.costPerMillion)} per million tokens`);
      return parts.join(", ");
    }

    function update(atOnce) {
      const users = loads[chosen];
      const listed = rows.map((row) => {
        const run = find(row.engine, users);
        const figures = run ? (engineOnly ? run.engineOnly : run.all) : null;
        return { row, run, figures, joules: figures ? figures.joulesPerToken : null };
      });
      // Coldest first. Engines without a measurement go last, because their place is unknown.
      listed.sort((a, b) => (a.joules || Infinity) - (b.joules || Infinity));

      const rowHeight = rows[0].element.offsetHeight;
      ranking.style.height = `${rowHeight * rows.length}px`;
      listed.forEach(({ row, run, figures, joules }, index) => {
        row.element.classList.toggle("unknown", !joules);
        row.element.style.order = index;
        row.value.textContent = "";
        if (joules) {
          row.value.append(formatAmount(joules), make("small", "", " J per token"));
          row.fill.style.background = heatColor(joules);
          row.detail.textContent = describe(run, figures, row.engine);
        } else if (run) {
          row.value.textContent = "Not measured";
          row.detail.textContent = run.remote
            ? "It ran on Google's GPU, and only the laptop's power was logged."
            : "There is no power log for this run.";
        } else {
          row.value.textContent = "Not tested";
          row.detail.textContent = `No benchmark was run with ${countUsers(users)}.`;
        }
        const share = joules ? Math.max(joules / mostEnergy, 0.008) : 0;
        if (atOnce) {
          row.y.set(index * rowHeight);
          row.length.set(share);
          row.fade.set(joules ? 1 : 0.72);
        } else {
          row.y.to(index * rowHeight);
          row.length.to(share);
          row.fade.to(joules ? 1 : 0.72);
        }
      });

      const coldest = listed[0];
      dial.style.setProperty("--heat", coldest.joules ? heatColor(coldest.joules) : "var(--ink)");
      byId("dial-value").textContent = users;
      byId("dial-unit").textContent = users === 1 ? "user" : "users";
      dial.setAttribute("aria-valuenow", users);
      dial.setAttribute("aria-valuetext", countUsers(users));
      labels.forEach((label, index) => label.classList.toggle("on", index === chosen));
    }

    // The dial itself.
    const dial = byId("dial");
    const face = dial.querySelector(".dial-turn");
    const angleOf = (index) => (index - (loads.length - 1) / 2) * DIAL_SWEEP;
    const lowest = angleOf(0);
    const highest = angleOf(loads.length - 1);
    const nearest = (angle) => clamp(Math.round((angle - lowest) / DIAL_SWEEP), 0, loads.length - 1);
    dial.setAttribute("aria-valuemin", loads[0]);
    dial.setAttribute("aria-valuemax", loads[loads.length - 1]);

    const labels = drawDialTicks(byId("dial-ticks"), loads, angleOf);
    const angle = new Spring(angleOf(chosen), 0.34, (degrees) => {
      face.style.transform = `rotate(${degrees}deg)`;
      choose(nearest(degrees));
    });

    /** Results change as the notch passes the middle between two settings, not on release. */
    function choose(index) {
      if (index === chosen) return;
      chosen = index;
      tick();
      update(false);
    }

    function pointerAngle(event) {
      const box = dial.getBoundingClientRect();
      return Math.atan2(
        event.clientX - box.left - box.width / 2, box.top + box.height / 2 - event.clientY
      ) * 180 / Math.PI;
    }
    let held = 0;
    let lastPointer = 0;
    let turns = [];
    let pressedAngle = 0;
    onDrag(dial, {
      start(event) {
        held = angle.value;
        active.delete(angle);
        lastPointer = pressedAngle = pointerAngle(event);
        turns = [[event.timeStamp, held]];
      },
      move(dx, dy, event) {
        // Add up small turns, so passing the bottom (from 180 to -180 degrees) causes no jump.
        const now = pointerAngle(event);
        let turn = now - lastPointer;
        if (turn > 180) turn -= 360;
        if (turn < -180) turn += 360;
        lastPointer = now;
        held += turn;
        turns.push([event.timeStamp, held]);
        while (turns.length > 2 && event.timeStamp - turns[0][0] > 90) turns.shift();
        angle.set(resist(held, lowest, highest, 70));
      },
      end(vx, vy, moved) {
        if (!moved) {
          // A tap goes to the setting that was tapped.
          angle.to(angleOf(nearest(pressedAngle)));
          return;
        }
        const first = turns[0];
        const last = turns[turns.length - 1];
        const seconds = (last[0] - first[0]) / 1000;
        const threw = Math.hypot(vx, vy) > 40 && seconds > 0;
        const speed = threw ? (last[1] - first[1]) / seconds : 0;
        angle.to(angleOf(nearest(angle.value + glide(speed, 0.99))), { speed, damping: threw ? 0.72 : 1 });
      },
    });
    onArrowKeys(dial, (step) => angle.to(angleOf(clamp(chosen + step, 0, loads.length - 1))));
    face.style.transform = `rotate(${angle.value}deg)`;

    const checkbox = byId("cache-switch");
    const knob = document.querySelector("#cache-switch-row .switch i");
    const slide = new Spring(0, 0.3, (x) => { knob.style.transform = `translate3d(${x}px,0,0)`; });
    checkbox.addEventListener("change", () => {
      engineOnly = checkbox.checked;
      slide.to(engineOnly ? 22 : 0, { damping: 0.8 });
      update(false);
    });

    new ResizeObserver(() => update(true)).observe(ranking.parentElement);
    darkTheme.addEventListener("change", () => update(true));
    update(true);
  }

  /** Explains the main finding with the engine whose energy per token fell the most. */
  function writeEnergyLead(measured) {
    let best = null;
    for (const quiet of measured) {
      for (const busy of measured) {
        if (quiet.engine !== busy.engine || quiet.users >= busy.users) continue;
        const drop = quiet.all.joulesPerToken / busy.all.joulesPerToken;
        if (!best || drop > best.drop) best = { quiet, busy, drop };
      }
    }
    if (!best) return;
    const { quiet, busy } = best;
    byId("energy-lead").textContent =
      `With ${countUsers(quiet.users)}, ${quiet.name} spent ${formatAmount(quiet.all.joulesPerToken)} joules on each ` +
      `token. With ${busy.users}, it spent ${formatAmount(busy.all.joulesPerToken)}. The GPU drew ` +
      `${Math.round(quiet.watts)} watts the first time and ${Math.round(busy.watts)} the second, so almost the same ` +
      "power was shared by far more answers. Turn the dial to compare.";
  }

  function drawDialTicks(svg, loads, angleOf) {
    const from = angleOf(0);
    const to = angleOf(loads.length - 1);
    const ticksPerSetting = 10;
    const count = Math.max(1, (loads.length - 1) * ticksPerSetting);
    for (let i = 0; i <= count; i++) {
      const main = i % ticksPerSetting === 0;
      svg.append(makeSvg("line", {
        x1: 0, x2: 0, y1: -112, y2: main ? -127 : -119,
        transform: `rotate(${from + (to - from) * i / count})`,
      }));
    }
    return loads.map((users, index) => {
      const radians = angleOf(index) * Math.PI / 180;
      const label = makeSvg("text", { x: Math.sin(radians) * 146, y: -Math.cos(radians) * 146 });
      label.textContent = users;
      svg.append(label);
      return label;
    });
  }

  // ---------------------------------------------------------------- quality

  function setUpQuality() {
    const quality = data.quality;
    if (!quality) return;
    byId("quality").hidden = false;
    const { questions, engines, threshold } = quality;
    const scored = engines.filter((engine) => !engine.invalid);
    const broken = engines.filter((engine) => engine.invalid);

    byId("quality-lead").textContent =
      `Each engine answered the same ${questions.length} questions as the uncompressed model. A score of 1 means ` +
      `the same meaning. ` +
      (scored.length ? `On average, ${joinNames(scored.map((e) => `${e.name} scored ${e.mean.toFixed(2)}`))}. ` : "") +
      (broken.length ? `${joinNames(broken.map((e) => e.name))} gave broken text, so it has no score. ` : "") +
      "Drag across the chart to pick a question.";

    // Chart: one column per question, one mark per engine.
    const plot = byId("score-plot");
    const area = byId("scores");
    const lens = byId("score-lens");
    const markClass = ["score-first", "score-second"];
    const top = 12;
    let width = 1;
    let columnWidth = 1;
    const left = 34;
    const lensSpring = new Spring(0, 0.28, (x) => { lens.style.transform = `translate3d(${x}px,0,0)`; });
    const columnX = (index) => left + index * columnWidth;

    function drawChart() {
      width = area.clientWidth;
      const bottom = area.clientHeight - 12;
      columnWidth = (width - left) / questions.length;
      const y = (score) => bottom - clamp(score, 0, 1) * (bottom - top);
      plot.replaceChildren();
      for (const score of [0, 0.5, 1]) {
        plot.append(makeSvg("line", { class: "rule", x1: left, x2: width, y1: y(score), y2: y(score) }));
        const label = makeSvg("text", { x: 0, y: y(score) + 5 });
        label.textContent = score;
        plot.append(label);
      }
      plot.append(makeSvg("line", { class: "limit", x1: left, x2: width, y1: y(threshold), y2: y(threshold) }));
      questions.forEach((question, index) => {
        const x = columnX(index) + columnWidth / 2;
        const scores = scored.map((engine) => question.answers[engine.id] ? question.answers[engine.id].score : null);
        const known = scores.filter((score) => score !== null);
        if (known.length > 1) {
          plot.append(makeSvg("line", {
            class: "stem", x1: x, x2: x, y1: y(Math.min(...known)), y2: y(Math.max(...known)),
          }));
        }
        scores.forEach((score, i) => {
          if (score === null) return;
          plot.append(makeSvg("circle", {
            class: markClass[i % 2], cx: x, cy: y(score), r: clamp(columnWidth * 0.24, 3.5, 6),
          }));
        });
      });
      lens.style.width = `${columnWidth}px`;
      lensSpring.set(columnX(chosen));
    }

    const legend = byId("score-legend");
    scored.forEach((engine, index) => {
      const item = make("span");
      const icon = makeSvg("svg", { viewBox: "0 0 12 12" });
      icon.append(makeSvg("circle", { class: markClass[index % 2], cx: 6, cy: 6, r: 5 }));
      item.append(icon, engine.name);
      legend.append(item);
    });
    legend.append(make("span", "", `Dashed line: ${threshold.toFixed(2)}, below this the meaning has drifted`));

    // Answers: the reference first, then every engine.
    const pager = byId("answers");
    const strip = pager.querySelector(".pager-strip");
    const cards = [{ id: null, name: "Uncompressed model" }, ...engines].map((engine) => {
      const card = make("article", engine.invalid ? "answer broken" : "answer");
      const title = make("h3", "", engine.name);
      const score = make("span");
      const text = make("p");
      title.append(score);
      card.append(title, text);
      strip.append(card);
      return { engine, card, score, text };
    });

    let chosen = -1;
    function choose(index) {
      if (index === chosen) return;
      chosen = index;
      const question = questions[index];
      byId("question").textContent = question.question;
      area.setAttribute("aria-valuenow", index + 1);
      area.setAttribute("aria-valuetext", `Question ${index + 1} of ${questions.length}`);
      for (const { engine, score, text } of cards) {
        const answer = engine.id === null ? { text: question.reference } : question.answers[engine.id];
        text.textContent = answer ? answer.text : "No answer was recorded.";
        if (engine.id === null) score.textContent = "reference";
        else if (engine.invalid) score.textContent = "not scored";
        else score.textContent = answer ? answer.score.toFixed(2) : "";
      }
      lensSpring.to(columnX(index));
    }
    const indexAt = (clientX) => {
      const x = clientX - area.getBoundingClientRect().left - left;
      return clamp(Math.floor(x / columnWidth), 0, questions.length - 1);
    };
    const chooseAt = (clientX) => {
      const index = indexAt(clientX);
      if (index !== chosen) tick();
      choose(index);
    };
    onDrag(area, {
      start: (event) => chooseAt(event.clientX),
      move: (dx, dy, event) => chooseAt(event.clientX),
      end() {},
    }, "x");
    area.addEventListener("click", (event) => chooseAt(event.clientX));
    onArrowKeys(area, (step) => choose(clamp(chosen + step, 0, questions.length - 1)));
    area.setAttribute("aria-valuemin", 1);
    area.setAttribute("aria-valuemax", questions.length);

    // Swiping between answers.
    let furthest = 0;
    let cardStep = 1;
    const offset = new Spring(0, 0.4, (x) => { strip.style.transform = `translate3d(${x}px,0,0)`; });
    /** Stops where a card starts at the left edge, or where the last card ends at the right. */
    function restingPlace(x) {
      return clamp(-Math.round(-x / cardStep) * cardStep, furthest, 0);
    }
    let grabbedAt = 0;
    onDrag(pager, {
      start() {
        active.delete(offset);
        grabbedAt = offset.value;
      },
      move(dx) {
        offset.set(resist(grabbedAt + dx, furthest, 0, pager.clientWidth));
      },
      end(vx) {
        const goal = restingPlace(offset.value + glide(vx, 0.994));
        offset.to(goal, { speed: vx, damping: Math.abs(vx) > 60 ? 0.86 : 1 });
      },
    }, "x");
    onArrowKeys(pager, (step) => {
      offset.to(clamp(restingPlace(offset.goal) - clamp(step, -99, 99) * cardStep, furthest, 0));
    });

    choose(0);
    new ResizeObserver(() => {
      drawChart();
      const padding = parseFloat(getComputedStyle(pager).paddingLeft);
      cardStep = cards[0].card.offsetWidth + 28;
      furthest = Math.min(0, pager.clientWidth - 2 * padding - strip.offsetWidth);
      offset.set(restingPlace(offset.goal));
    }).observe(area);
  }

  // ---------------------------------------------------------------- cache

  function setUpCache() {
    const cache = data.cache;
    if (!cache) return;
    byId("cache").hidden = false;
    const misses = cache.total - cache.hits;
    byId("cache-title").textContent = `${Math.round(cache.hits / cache.total * 100)}% of questions never reached an engine`;
    byId("cache-lead").textContent =
      `The gateway found a saved answer in ${cache.hitMilliseconds.toFixed(1)} milliseconds on average. ` +
      "The benchmark picks its questions from a fixed list, so real visitors would probably repeat themselves less.";
    byId("cache-hits").textContent = wholeNumber.format(cache.hits);
    byId("cache-misses").textContent = wholeNumber.format(misses);
    if (cache.prefix) {
      byId("cache-note").textContent =
        `The custom runtime also reused the start of the prompt in ${cache.prefix.hits} of ${cache.prefix.total} ` +
        `requests, which saved about ${Math.round(cache.prefix.tokensSaved)} tokens each time.`;
    }

    // Each dot has two places: in arrival order, and sorted with all hits first.
    const dots = [];
    let nextHit = 0;
    let nextMiss = cache.hits;
    for (let i = 0; i < cache.order.length; i++) {
      const hit = cache.order[i] === "1";
      dots.push({ hit, from: i, to: hit ? nextHit++ : nextMiss++ });
    }

    const canvas = byId("cache-canvas");
    canvas.setAttribute("aria-label", `${cache.hits} of ${cache.total} questions answered from the cache`);
    let sorted = 0;
    const view = setUpCanvas(canvas, (context, width, height) => {
      let pitch = 16;
      let rows;
      do {
        pitch -= 0.25;
        rows = Math.floor(height / pitch);
      } while (pitch > 2 && Math.ceil(dots.length / rows) * pitch > width);
      const radius = pitch * 0.36;
      const hits = new Path2D();
      const others = new Path2D();
      for (const dot of dots) {
        const fromX = (Math.floor(dot.from / rows) + 0.5) * pitch;
        const fromY = (dot.from % rows + 0.5) * pitch;
        const toX = (Math.floor(dot.to / rows) + 0.5) * pitch;
        const toY = (dot.to % rows + 0.5) * pitch;
        // Dots on the left leave first, so the change passes across the field like a wave.
        const share = clamp(sorted * 1.6 - dot.from / dots.length * 0.6, 0, 1);
        const eased = share * share * (3 - 2 * share);
        const x = fromX + (toX - fromX) * eased;
        const y = fromY + (toY - fromY) * eased;
        const path = dot.hit ? hits : others;
        path.moveTo(x + radius, y);
        path.arc(x, y, radius, 0, 7);
      }
      const styles = getComputedStyle(document.documentElement);
      context.globalAlpha = 0.3;
      context.fillStyle = styles.getPropertyValue("--ink");
      context.fill(others);
      context.globalAlpha = 1;
      context.fillStyle = styles.getPropertyValue("--cold");
      context.fill(hits);
    });

    const arrange = new Spring(0, 1.1, (value) => {
      sorted = clamp(value, 0, 1);
      view.redraw();
    });
    const control = byId("cache-order");
    const thumb = control.querySelector(".segment-thumb");
    const buttons = [...control.querySelectorAll("button")];
    const slide = new Spring(0, 0.32, (share) => { thumb.style.transform = `translate3d(${share * 100}%,0,0)`; });
    let chosen = 0;
    function select(index) {
      chosen = index;
      buttons.forEach((button, i) => {
        button.setAttribute("aria-checked", String(i === index));
        button.tabIndex = i === index ? 0 : -1;
      });
      slide.to(index, { damping: 0.85 });
      arrange.to(index);
    }
    buttons.forEach((button, index) => button.addEventListener("click", () => select(index)));
    onArrowKeys(control, (step) => {
      select(clamp(chosen + step, 0, 1));
      buttons[chosen].focus();
    });
    select(0);
  }

  // ---------------------------------------------------------------- first word

  function setUpSpeed() {
    const runs = data.runs.filter((run) => run.firstWordP95 !== null);
    if (!runs.length) return;
    byId("speed").hidden = false;
    runs.sort((a, b) => a.firstWordP95 - b.firstWordP95);

    byId("speed-lead").textContent =
      "This is how long people wait before the first word appears. Each dot is the time that 95 of 100 requests " +
      `stayed within. The project's target is ${data.targetSeconds} second${data.targetSeconds === 1 ? "" : "s"}. ` +
      "Drag the line to try a stricter or looser one.";

    // Waiting times go from hundredths of a second to minutes, so each step on the ruler is 10 times.
    const low = 0.02;
    const high = 200;
    const shareOf = (seconds) => Math.log(clamp(seconds, low, high) / low) / Math.log(high / low);
    const secondsAt = (share) => low * (high / low) ** share;

    const markers = runs.map((run) => {
      const row = make("div", "ruler-row");
      const label = make("span", "", run.name + " ");
      label.append(make("em", "", countUsers(run.users)));
      const plot = make("div", "ruler-plot");
      const dot = make("i");
      dot.style.left = `${shareOf(run.firstWordP95) * 100}%`;
      dot.title = `${formatAmount(run.firstWordP95)} s`;
      plot.append(dot);
      row.append(label, plot);
      byId("ruler-rows").append(row);
      return { run, dot };
    });
    for (const [seconds, text] of [[0.1, "0.1 s"], [1, "1 s"], [10, "10 s"], [100, "100 s"]]) {
      const mark = make("span", "", text);
      mark.style.left = `${shareOf(seconds) * 100}%`;
      byId("ruler-axis").append(mark);
    }

    const target = byId("target");
    const grip = target.querySelector(".target-grip");
    const reset = byId("target-reset");
    const axis = byId("ruler-axis");
    const goalShare = shareOf(data.targetSeconds);
    reset.textContent = `Back to the ${data.targetSeconds} s target`;
    let width = 1;

    const place = new Spring(goalShare, 0.3, (share) => {
      const inside = clamp(share, 0, 1);
      const onTarget = Math.abs(inside - goalShare) < 0.002;
      const seconds = onTarget ? data.targetSeconds : secondsAt(inside);
      target.style.transform = `translate3d(${share * width}px,0,0)`;
      const text = `${formatAmount(seconds)} s`;
      grip.textContent = text;
      target.setAttribute("aria-valuenow", seconds.toFixed(2));
      target.setAttribute("aria-valuetext", text);
      let passed = 0;
      for (const { run, dot } of markers) {
        const inTime = run.firstWordP95 <= seconds;
        dot.classList.toggle("late", !inTime);
        if (inTime) passed++;
      }
      byId("speed-title").textContent =
        `${passed} of ${runs.length} setups start answering within ${formatAmount(seconds)} second${seconds === 1 ? "" : "s"}`;
      reset.disabled = onTarget;
    });
    target.setAttribute("aria-valuemin", low);
    target.setAttribute("aria-valuemax", high);

    let grabbedAt = 0;
    onDrag(target, {
      start() {
        active.delete(place);
        grabbedAt = place.value;
      },
      move(dx) {
        const wanted = resist(grabbedAt + dx / width, 0, 1, 0.3);
        // The real target holds on lightly, so it is easy to find again.
        const nearGoal = Math.abs(wanted - goalShare) * width < 7;
        if (nearGoal && place.value !== goalShare) tick();
        place.set(nearGoal ? goalShare : wanted);
      },
      end(vx) {
        const speed = vx / width;
        place.to(clamp(place.value + glide(speed, 0.99), 0, 1), { speed });
      },
    });
    onArrowKeys(target, (step) => place.to(clamp(place.goal + (Number.isFinite(step) ? step * 0.02 : step), 0, 1)));
    reset.addEventListener("click", () => {
      place.to(goalShare);
      target.focus({ preventScroll: true });
    });
    new ResizeObserver(() => {
      width = axis.clientWidth;
      place.onChange(place.value);
    }).observe(axis);
  }

  // ---------------------------------------------------------------- the sheet with all numbers

  function fillSheet() {
    const body = byId("sheet-body");
    for (const table of data.tables) {
      body.append(make("h3", "", table.title));
      const scroller = make("div", "table-scroll");
      const element = make("table");
      const headRow = element.createTHead().insertRow();
      for (const column of table.columns) {
        const cell = make("th", "", column);
        cell.scope = "col";
        headRow.append(cell);
      }
      const rows = element.createTBody();
      for (const row of table.rows) {
        const line = rows.insertRow();
        for (const value of row) line.insertCell().textContent = value;
      }
      scroller.append(element);
      body.append(scroller);
      for (const note of table.notes) body.append(make("p", "note", note));
    }
    for (const series of data.series) body.append(make("h3", "", series.title), drawSeries(series));
  }

  /** Draws one line chart. Values change in steps, so the line does too. */
  function drawSeries(series) {
    const box = make("div");
    const lastTime = series.points[series.points.length - 1][0] || 1;
    const highest = Math.max(...series.points.map((point) => point[1])) || 1;
    const path = series.points.map(([time, value], index) => {
      const x = time / lastTime * 1000;
      const y = 145 - value / highest * 140;
      return index ? `H${x.toFixed(1)}V${y.toFixed(1)}` : `M${x.toFixed(1)} ${y.toFixed(1)}`;
    }).join("");
    const chart = makeSvg("svg", {
      class: "series", viewBox: "0 0 1000 150", preserveAspectRatio: "none", role: "img",
      "aria-label": `${series.title}. Highest value ${formatAmount(highest)}.`,
    });
    chart.append(makeSvg("path", { d: path }));
    const labels = make("div", "series-labels");
    labels.append(
      make("span", "", "0 s"), make("span", "", `highest ${formatAmount(highest)}`),
      make("span", "", `${formatAmount(lastTime)} s`)
    );
    box.append(chart, labels);
    return box;
  }

  function setUpSheet() {
    const sheet = byId("sheet");
    const scrim = byId("scrim");
    const behind = [byId("page"), byId("dock")];
    const opener = byId("open-sheet");
    let filled = false;
    let isOpen = false;
    let height = 1;

    const y = new Spring(0, 0.38, (value) => {
      sheet.style.transform = `translate3d(0,${value}px,0)`;
      scrim.style.opacity = 0.5 * clamp(1 - value / height, 0, 1);
      if (!isOpen && value >= height - 1) {
        sheet.hidden = scrim.hidden = true;
        active.delete(y);
      }
    });

    function open() {
      if (isOpen) return;
      const wasClosed = sheet.hidden;
      isOpen = true;
      if (!filled) {
        fillSheet();
        filled = true;
      }
      sheet.hidden = scrim.hidden = false;
      height = sheet.offsetHeight;
      if (wasClosed) y.set(height);
      // The page behind cannot be reached with the keyboard while the sheet is open.
      for (const element of behind) element.inert = true;
      document.documentElement.style.overflow = "hidden";
      y.to(0);
      byId("sheet-body").focus({ preventScroll: true });
    }

    function close(speed = 0) {
      isOpen = false;
      for (const element of behind) element.inert = false;
      document.documentElement.style.overflow = "";
      y.to(height + 40, { speed });
      opener.focus({ preventScroll: true });
    }

    let grabbedAt = 0;
    onDrag(byId("sheet-handle"), {
      start() {
        active.delete(y);
        grabbedAt = y.value;
      },
      move(dx, dy) {
        y.set(resist(grabbedAt + dy, 0, Infinity, 240));
      },
      end(vx, vy) {
        // Where the sheet would come to rest decides, so a short quick flick is enough to close it.
        if (y.value + glide(vy) > height * 0.4) close(vy);
        else {
          isOpen = true;
          y.to(0, { speed: vy, damping: 0.84 });
        }
      },
    });

    const closeButton = byId("close-sheet");
    // The button sits on the drag area. Without this, pressing it would start a drag.
    closeButton.addEventListener("pointerdown", (event) => event.stopPropagation());
    closeButton.addEventListener("click", () => close());
    scrim.addEventListener("click", () => close());
    opener.addEventListener("click", open);
    pressable(opener);
    addEventListener("keydown", (event) => {
      if (event.key === "Escape" && isOpen) close();
    });
    addEventListener("resize", () => {
      if (!sheet.hidden) height = sheet.offsetHeight;
    });
  }

  // ---------------------------------------------------------------- the dock

  function setUpDock() {
    const names = [["race", "Race"], ["energy", "Energy"], ["quality", "Quality"], ["cache", "Cache"], ["speed", "Speed"]];
    const holder = byId("dock-links");
    const thumb = holder.querySelector(".dock-thumb");
    const links = [];
    for (const [id, text] of names) {
      const section = byId(id);
      if (section.hidden) continue;
      const link = make("a", "", text);
      link.href = `#${id}`;
      holder.append(link);
      links.push({ link, section });
      pressable(link);
      link.addEventListener("click", (event) => {
        event.preventDefault();
        const top = id === names[0][0] ? 0 : section.getBoundingClientRect().top + scrollY - 24 + sectionGap(section);
        scrollTo({ top, behavior: reducedMotion.matches ? "auto" : "smooth" });
      });
    }
    if (!links.length) {
      holder.hidden = true;
      return;
    }

    /** Sections start with a large empty space. Skip most of it when jumping to one. */
    function sectionGap(section) {
      return parseFloat(getComputedStyle(section).paddingTop) - 24;
    }

    const x = new Spring(0, 0.36, (value) => { thumb.style.transform = `translate3d(${value}px,0,0)`; });
    const width = new Spring(60, 0.36, (value) => { thumb.style.width = `${value}px`; });
    let current = null;
    function follow(atOnce) {
      let now = links[0];
      for (const item of links) {
        if (item.section.getBoundingClientRect().top < innerHeight * 0.4) now = item;
      }
      if (now === current && !atOnce) return;
      if (current) current.link.removeAttribute("aria-current");
      current = now;
      now.link.setAttribute("aria-current", "true");
      if (atOnce) {
        x.set(now.link.offsetLeft);
        width.set(now.link.offsetWidth);
      } else {
        x.to(now.link.offsetLeft);
        width.to(now.link.offsetWidth);
      }
    }
    addEventListener("scroll", () => follow(false), { passive: true });
    new ResizeObserver(() => follow(true)).observe(holder);
  }

  /** Turns "2026-10-01 07:46 UTC" into "1 October 2026". Unknown formats are shown unchanged. */
  function formatDate(text) {
    const date = new Date(text.replace(" UTC", "Z").replace(" ", "T"));
    if (Number.isNaN(date.getTime())) return text;
    return new Intl.DateTimeFormat("en-GB", { dateStyle: "long", timeZone: "UTC" }).format(date);
  }

  byId("generated").textContent = `Results from ${formatDate(data.generated)}`;
  setUpRace();
  setUpEnergy();
  setUpQuality();
  setUpCache();
  setUpSpeed();
  setUpSheet();
  setUpDock();
})();
