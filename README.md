# Karl Bushby – map short (720x1280, 30 fps, 111 s)

Everything needed to render the full video from your voiceover.
No paid tools, no API keys. Terrain = NASA Blue Marble (free, comes with the `basemap-data` pip package).

## Render it on GitHub (no setup on your PC)
1. Create a new GitHub repo and upload **everything in this folder** (keep the `.github` folder).
2. Open the repo -> **Actions** -> **Render video** -> **Run workflow**.
   - Tip: type `10` in the box first to render only the first 10 seconds as a quick test.
3. When it finishes, open the run and download the **karl-bushby-video** artifact (a zip containing the MP4).
   The full render takes roughly 10-25 minutes depending on the runner.

## Render it on your own computer
```
pip install -r requirements.txt     # also needs ffmpeg installed
python prep_texture.py               # once (about 10 seconds)
python render.py                     # full video -> output/karl_bushby_full.mp4
python render.py --end 10            # quick 10-second preview
python render.py --test 5 30 60 100  # contact sheet of single frames -> output/test.png
```

## What to edit
* `timeline.py` – caption/phrase timings, camera path (`CAMERA`), and where the walker is over time (`ROUTE_SCHEDULE`).
* `assets/voiceover.mp3` – replace with a new recording, then retime `PHRASES` in `timeline.py`.
* `render.py` – the look: icons, labels, colours and each scene's overlays (search for the phrase you want, e.g. `Darién`, `Caspian`, `ice`).
  `YEARS_TXT` near the top controls the "27 years" tag in the intro.

## Check before you publish (facts)
* The first line says **27 years**, the ending says **28 years and one day**. Pick one number and re-record or retime.
* "the **only** person in history" – check this claim; news reports describe him as completing the walk, I did not find a source for "only person".
* Names are spelled **Karl Bushby** and **Dimitri Kieffer** in the captions (sources spell it Dimitri/Dimitry Kieffer; some say French, some French-American).
* Not verified against sources: Panama jail for 18 days, the 2013 ban and the walk to the embassy in Washington, "11 years in Russia".
* The route line is **illustrative** (main cities only), not his exact track.

## Credits
NASA Blue Marble imagery (via `basemap-data`), country outlines from world.geo.json, Montserrat font (SIL Open Font License).
