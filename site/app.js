(() => {
  "use strict";

  const trajectoryVideo = document.querySelector("#trajectory-video");
  const trajectorySources = {
    "02": { webm: "assets/kitti_seq02_raw_tta_bev.webm", mp4: "assets/kitti_seq02_raw_tta_bev.mp4" },
    "08": { webm: "assets/kitti_seq08_raw_tta_bev.webm", mp4: "assets/kitti_seq08_raw_tta_bev.mp4" }
  };
  const pointcloudVideo = document.querySelector("#pointcloud-video");
  const pointcloudSources = {
    "030": { webm: "assets/pointcloud_seq01_case030_cumulative.webm", mp4: "assets/pointcloud_seq01_case030_cumulative.mp4", label: "CASE 030 / SEQ 01 / CENTER 1005", note: "Frames are accumulated without discarding earlier points. Raw VGGT and AdaVGGT are independently aligned to KITTI ground truth, then rendered in the same fixed center-frame GT coordinate system." },
    "038": { webm: "assets/pointcloud_seq02_case038_cumulative.webm", mp4: "assets/pointcloud_seq02_case038_cumulative.mp4", label: "CASE 038 / SEQ 02 / CENTER 1665", note: "Matched frames and camera parameters isolate the change in reconstruction quality between Raw VGGT and AdaVGGT." },
    "027": { webm: "assets/pointcloud_seq06_case027_cumulative.webm", mp4: "assets/pointcloud_seq06_case027_cumulative.mp4", label: "CASE 027 / SEQ 06 / CENTER 675", note: "Compare sharper objects, more consistent structure, and a cleaner road surface as the same sequence is reconstructed." }
  };

  function replaceVideoSources(video, sourceMap) {
    if (!video || !sourceMap) return;
    const currentTime = Number.isFinite(video.currentTime) ? video.currentTime : 0;
    const wasPlaying = !video.paused;
    video.pause();
    video.querySelector('source[data-video-source="webm"]').src = sourceMap.webm;
    video.querySelector('source[data-video-source="mp4"]').src = sourceMap.mp4;
    video.load();
    video.addEventListener("loadedmetadata", () => {
      if (currentTime > 0 && Number.isFinite(video.duration)) video.currentTime = Math.min(currentTime, video.duration);
      if (wasPlaying) video.play().catch(() => {});
    }, { once: true });
  }

  document.querySelectorAll("[data-trajectory]").forEach((button) => {
    button.addEventListener("click", () => {
      const key = button.dataset.trajectory;
      document.querySelectorAll("[data-trajectory]").forEach((item) => {
        const active = item === button;
        item.classList.toggle("is-active", active);
        item.setAttribute("aria-pressed", String(active));
      });
      replaceVideoSources(trajectoryVideo, trajectorySources[key]);
    });
  });

  const sceneLabel = document.querySelector("#scene-video-label");
  const sceneNote = document.querySelector("#scene-video-note");
  document.querySelectorAll("[data-scene]").forEach((button) => {
    button.addEventListener("click", () => {
      const key = button.dataset.scene;
      const source = pointcloudSources[key];
      document.querySelectorAll("[data-scene]").forEach((item) => {
        const active = item === button;
        item.classList.toggle("is-active", active);
        item.setAttribute("aria-selected", String(active));
      });
      if (!source) return;
      if (sceneLabel) sceneLabel.textContent = source.label;
      if (sceneNote) sceneNote.textContent = source.note;
      replaceVideoSources(pointcloudVideo, source);
    });
  });

  // Do not let an absent future scene asset leave an opaque browser error.
  // The tab remains useful as a provenance label until its renderer output is added.
  [trajectoryVideo, pointcloudVideo].forEach((video) => {
    if (!video) return;
    video.addEventListener("error", () => {
      video.closest(".video-stage, .scene-player")?.classList.add("media-error");
    });
  });
})();
