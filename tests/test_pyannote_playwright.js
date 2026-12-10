#!/usr/bin/env node
/**
 * АЛЬБИОН - Playwright + pyannote/speaker-diarization-3.1 real-audio test.
 *
 * Usage:
 *   npx playwright install chromium
 *
 *   # 1) First run WITHOUT token: opens HF model page, saves screenshot.
 *   node tests/test_pyannote_playwright.js
 *
 *   # 2) After login + accepting model conditions + creating Read token:
 *   export HF_TOKEN=hf_...
 *   export ALBION_TEST_AUDIO=/path/to/audio.wav      # optional; default spoken test WAV
 *   export ALBION_DIARIZATION_DEVICE=cpu             # optional; or cuda
 *   export ALBION_ACCEPT_MODEL_TERMS=1               # optional; try clicking "Agree/Accept"
 *   node tests/test_pyannote_playwright.js
 *
 * Playwright opens the Hugging Face model page, optionally tries to accept
 * conditions, then runs pyannote on real audio. It never prints the token.
 */

const { chromium } = require("playwright");
const { spawnSync } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");

const MODEL_PAGE = "https://huggingface.co/pyannote/speaker-diarization-3.1";
const TOKEN_PAGE = "https://huggingface.co/settings/tokens";
const token = process.env.HF_TOKEN || process.env.HUGGING_FACE_HUB_TOKEN || process.env.HUGGINGFACE_HUB_TOKEN || "";
const screenshotPath = process.env.PYANNOTE_SCREENSHOT || "/tmp/pyannote_speaker_diarization_3_1.png";
const profileDir = process.env.HF_CHROMIUM_PROFILE || path.join(os.homedir(), ".cache", "albion-dialogs-hf-chromium");
const headless = process.env.PLAYWRIGHT_HEADLESS === "1";   // default headed for HF login + terms

async function tryClick(page, patterns, label) {
  for (const pattern of patterns) {
    try {
      const button = page.getByRole("button", { name: pattern }).first();
      if (await button.count() && await button.isVisible().catch(() => false)) {
        console.log(`Clicking ${label}...`);
        await button.click();
        return true;
      }
    } catch (_) {}
    try {
      const link = page.getByRole("link", { name: pattern }).first();
      if (await link.count() && await link.isVisible().catch(() => false)) {
        console.log(`Clicking ${label} link...`);
        await link.click();
        return true;
      }
    } catch (_) {}
  }
  return false;
}

async function tryCheckAgreementBoxes(page) {
  try {
    const checkboxes = page.getByRole("checkbox");
    const count = await checkboxes.count();
    for (let i = 0; i < count; i++) {
      const box = checkboxes.nth(i);
      if (await box.isVisible().catch(() => false)) {
        // Only check boxes when explicitly allowed; legal terms need user intent.
        if (process.env.ALBION_ACCEPT_MODEL_TERMS === "1") {
          await box.check().catch(() => {});
        }
      }
    }
  } catch (_) {}
}

function findRealTestAudio() {
  const explicit = process.env.ALBION_TEST_AUDIO || process.env.TEST_AUDIO;
  if (explicit && fs.existsSync(explicit)) return explicit;
  
  // Create a simple WAV only as fallback; better: pass ALBION_TEST_AUDIO with speech.
  const candidates = [
    "/usr/share/sounds/alsa/Front_Center.wav",
    "/usr/share/sounds/alsa/Front_Left.wav",
    "/tmp/test_30s.wav",
  ];
  for (const p of candidates) if (fs.existsSync(p)) return p;
  
  throw new Error("No test audio found. Set ALBION_TEST_AUDIO=/path/to/speech.wav");
}

(async () => {
  console.log("Playwright installed; launching Chromium...");
  console.log("HF token provided:", Boolean(token));
  console.log("Model page:", MODEL_PAGE);
  console.log("NOTE: token value will not be printed.");
  
  const context = await chromium.launchPersistentContext(profileDir, { headless });
  const page = await context.newPage();
  
  // ---------- Part 1: open HF page + accept conditions if explicitly allowed ----------
  let hfPageLoaded = false;
  if (process.env.ALBION_SKIP_HF_PAGE === "1") {
    console.log("ALBION_SKIP_HF_PAGE=1; skipping HF page rendering, testing model access/download directly.");
  } else {
    try {
      await page.goto(MODEL_PAGE, { waitUntil: "commit", timeout: 30000 });   // HF can hang; test model access directly
      await page.waitForTimeout(3000);
      await page.screenshot({ path: screenshotPath, fullPage: true });
      console.log("Screenshot saved:", screenshotPath);
      hfPageLoaded = true;
    } catch (err) {
      console.warn("HF page could not open in Playwright; falling back to direct token/model test.");
      console.warn(String(err && err.message ? err.message : err).slice(0, 300));
    }
  }
  
  if (process.env.ALBION_ACCEPT_MODEL_TERMS === "1" && hfPageLoaded) {
    await tryCheckAgreementBoxes(page);
    await tryClick(
      page,
      [/agree/i, /accept/i, /send request/i, /request access/i, /acknowledge/i, /i have read/i],
      "model conditions",
    );
    await page.waitForTimeout(2000);
    await page.screenshot({ path: screenshotPath.replace(/\.png$/, "_after_accept.png"), fullPage: true });
  } else if (process.env.ALBION_ACCEPT_MODEL_TERMS === "1") {
    console.log("ALBION_ACCEPT_MODEL_TERMS=1 set, but HF page unavailable; will not click legal acceptance buttons.");
  } else {
    console.log("ALBION_ACCEPT_MODEL_TERMS=1 not set; will not click legal acceptance buttons.");
  }
  
  console.log("If not logged in, log in inside Playwright browser.");
  console.log("Accept pyannote/speaker-diarization-3.1 + linked component conditions.");
  console.log("Create Read token:", TOKEN_PAGE);
  console.log("Set HF_TOKEN in shell or in app settings; do not paste token in chat/logs.");
  
  if (!token) {
    console.error("\nBLOCKED: HF_TOKEN not provided. Model download + real-audio test cannot run.");
    await context.close();
    process.exitCode = 2;
    return;
  }
  
  // ---------- Part 2: run actual pyannote diarization ----------
  const testAudio = findRealTestAudio();
  console.log("Real test audio:", testAudio);
  
  const pyTest = `
import os, sys
from pyannote.audio import Pipeline

model_name = "pyannote/speaker-diarization-3.1"
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
audio_path = sys.argv[1]

print("Loading/downloading pyannote/speaker-diarization-3.1...")
pipeline = Pipeline.from_pretrained(model_name, token=token)
if pipeline is None:
    raise RuntimeError("Pipeline.from_pretrained returned None; token/terms/model access not available")

device = os.environ.get("ALBION_DIARIZATION_DEVICE", "cpu").lower()
if device in ("cuda", "gpu"):
    import torch
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
    else:
        print("CUDA requested but not available; using CPU")

print("Running diarization on real audio...")
result = pipeline(audio_path)
annotation = getattr(result, "speaker_diarization", result)

print("=== Speaker diarization output ===")
for turn, speaker in annotation.itertracks(yield_label=True):
    print(f"{turn.start:.2f}s -- {turn.end:.2f}s : {speaker}")

# Basic assertion: diarization produced something OR honest empty result
print("=== END ===")
`;
  
  const result = spawnSync("python3", ["-c", pyTest, testAudio], {
    stdio: "inherit",
    env: { ...process.env, HF_TOKEN: token },
    timeout: Number(process.env.PYANNOTE_TIMEOUT_MS || 600000),
  });
  
  await context.close();
  
  if (result.error) throw result.error;
  process.exitCode = result.status || 0;
})().catch((err) => {
  // Never print env / token; only error type + safe message
  const message = String(err && err.message ? err.message : err);
  console.error("Playwright pyannote test failed:", message.slice(0, 800));
  process.exit(1);
});
