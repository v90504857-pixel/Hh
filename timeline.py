"""
TIMELINE DATA  (edit this file to retime the video)
All times are in seconds from the start of assets/voiceover.mp3.
"""

# ----------------------------------------------------------------------------
# 1) CAPTIONS / SPOKEN PHRASES  (text, start, end, highlighted words)
#    Word timings inside a phrase are spread by word length, so each phrase only
#    needs correct start/end times (taken from the pauses in the audio).
# ----------------------------------------------------------------------------
PHRASES = [
    ("This man has been walking for 27 years to become the only person in history to walk around the entire planet with just one rule", 0.05, 8.17, {"27", "years", "one", "rule"}),
    ("No transport of any kind.", 8.72, 10.57, {"no", "transport"}),
    ("Karl Bushby began his journey in 1998 from the southern edge of Chile, saying,", 11.17, 15.70, {"1998", "chile"}),
    ("I'll return home only on foot.", 16.11, 17.99, {"only", "on", "foot"}),
    ("After two years, he had crossed all of South America and faced his first major obstacle,", 18.53, 23.08, {"two", "years", "obstacle"}),
    ("the Darién Gap,", 23.43, 24.31, {"darién", "gap"}),
    ("one of the deadliest places on Earth.", 24.64, 26.45, {"deadliest"}),
    ("Impenetrable jungle, smugglers and armed clashes between rebels and the military.", 26.88, 31.44, {"jungle", "smugglers", "armed", "clashes", "rebels", "military"}),
    ("He somehow made it out alive.", 31.93, 33.47, {"alive"}),
    ("Then Panama jailed him for 18 days for entering without a visa.", 33.80, 37.65, {"panama", "jailed", "18", "days", "visa"}),
    ("By 2006, he had reached the Bering Strait, which separates North America from Russia.", 38.21, 42.81, {"2006", "bering", "strait"}),
    ("He and French traveler Dimitri Kieffer crossed the frozen strait on foot.", 43.26, 46.91, {"frozen", "foot"}),
    ("In 14 days,", 47.32, 48.25, {"14", "days"}),
    ("Russia detained them on arrival.", 48.70, 50.18, {"detained"}),
    ("Strict visa limits, then forced him to leave Russia every 90 days and return to the exact same spot.", 50.69, 56.36, {"visa", "90", "days"}),
    ("After a ban in 2013, he even walked thousands of kilometers the wrong way to Russia's embassy in Washington.", 56.80, 62.94, {"ban", "2013", "wrong", "washington"}),
    ("In total, Russia took 11 years.", 63.47, 65.88, {"11", "years"}),
    ("Then came the pandemic and a dead end, the Caspian Sea, with Russia and Iran closed.", 66.35, 71.83, {"pandemic", "caspian", "closed"}),
    ("So he made one swim across, using a support boat only for rest and sleep.", 72.30, 77.64, {"swim", "boat", "rest", "sleep"}),
    ("He, American, Angela Maxwell and two Azerbaijani swimmers crossed 288km in 31 days.", 77.94, 84.82, {"288km", "31", "days"}),
    ("In 2025, he walked into Europe.", 85.26, 87.26, {"2025", "europe"}),
    ("One sea remained, the English Channel, and it took about 20 hours of swimming over three days.", 87.76, 93.10, {"english", "channel", "20", "hours", "three", "days"}),
    ("On October 5, 2026, he landed in England, then walked the last 400 km to Hull.", 93.52, 99.17, {"october", "5", "2026", "400", "km", "hull"}),
    ("On November 2, 2026, 28 years and one day after he began, Karl Bushby reached his mother's front door.", 99.60, 106.70, {"november", "2", "2026", "28", "years", "door"}),
    ("50,000 kilometers.", 107.21, 108.67, {"50,000", "kilometers"}),
    ("Four continents.", 108.91, 109.82, {"four", "continents"}),
    ("One rule.", 110.10, 110.68, {"one", "rule"}),
]

VIDEO_END = 111.07   # seconds (length of the voiceover)

# ----------------------------------------------------------------------------
# 2) CAMERA KEYS from 18.45s onward.
#    (time, longitude, latitude, zoom, rotation_deg, tilt_deg)
#    zoom = pixels per degree of longitude (bigger = closer). tilt max ~60.
#    The first 18 seconds (hook + intro) are built in render.py.
# ----------------------------------------------------------------------------
CAMERA = [
    (20.0, -70.0, -25.0, 7.5, 10, 44),     # down South America
    (23.0, -75.5, 3.0, 9.5, -8, 46),
    (24.1, -77.85, 8.35, 70, 14, 50),      # Darien Gap
    (26.5, -77.85, 8.4, 88, -10, 52),
    (31.4, -77.9, 8.5, 100, -22, 54),
    (33.2, -78.6, 8.8, 40, -10, 48),
    (34.3, -79.45, 9.0, 24, 6, 50),        # Panama
    (37.7, -79.45, 9.1, 28, -6, 52),
    (39.6, -120.0, 38.0, 5.5, 10, 44),     # whip north
    (41.4, -150.0, 62.0, 8, -10, 46),
    (42.9, -169.0, 65.9, 18, 0, 48),       # Bering Strait
    (44.3, -169.0, 65.9, 44, -20, 56),
    (46.9, -169.2, 66.0, 52, -28, 54),
    (48.2, -169.5, 66.1, 36, -12, 52),
    (50.3, -169.5, 66.1, 32, 6, 52),
    (52.2, -169.0, 66.0, 14, 8, 46),
    (56.3, -170.0, 66.0, 12, -6, 46),
    (58.4, -120.0, 50.0, 5.0, 8, 42),      # wrong way to Washington
    (60.6, -77.04, 38.9, 16, -8, 48),
    (62.9, -77.04, 39.2, 18, 4, 48),
    (64.6, 130.0, 60.0, 4.6, 12, 44),      # back to Siberia
    (66.4, 100.0, 52.0, 4.8, -4, 42),
    (67.6, 75.0, 43.0, 3.8, -6, 40),       # pandemic over Asia
    (68.9, 50.5, 42.2, 14, 10, 46),        # Caspian Sea
    (71.9, 50.8, 43.0, 15, -10, 48),
    (73.3, 50.5, 42.2, 16, -8, 48),
    (77.6, 50.4, 41.8, 18, 10, 52),
    (80.0, 50.4, 42.0, 15, 0, 44),
    (84.9, 50.2, 41.9, 13, -6, 44),
    (85.6, 40.0, 43.0, 7.5, -10, 42),      # into Europe
    (87.3, 18.0, 46.0, 7, 8, 44),
    (88.0, 8.0, 49.0, 10, 0, 44),
    (90.2, 1.6, 51.0, 50, -15, 54),        # English Channel
    (93.2, 1.5, 51.0, 66, -25, 56),
    (94.4, 1.2, 51.2, 56, -10, 54),
    (96.2, -0.4, 52.0, 26, 10, 50),
    (99.2, -0.35, 53.3, 24, 0, 48),
    (100.6, -0.33, 53.74, 60, 15, 52),     # Hull
    (104.0, -0.33, 53.74, 70, -10, 54),
    (106.9, -0.33, 53.74, 76, 0, 54),
    (112.0, -0.33, 53.74, 76, 0, 54),
]

# ----------------------------------------------------------------------------
# 3) WHERE THE WALKER IS.  (time, waypoint_index)  -> see WAYPOINTS in render.py
#    Index 0 = Punta Arenas ... last = Hull.  Fractions are interpolated.
# ----------------------------------------------------------------------------
ROUTE_SCHEDULE = [
    (12.70, 0.0), (18.45, 0.25),
    (18.60, 0.25), (23.00, 6.0),      # South America -> Turbo
    (26.88, 6.0), (31.44, 11.0),      # through the Darien Gap
    (31.44, 11.0), (33.40, 12.0),     # out alive -> Panama City
    (37.65, 12.0),
    (38.21, 12.0), (42.80, 18.0),     # Panama -> Alaska (Wales)
    (43.26, 18.0), (46.91, 19.0),     # across the frozen strait
    (63.47, 19.0), (65.88, 23.0),     # Russia -> Mongolia (11 years)
    (66.35, 23.0), (68.90, 29.0),     # -> Caspian shore
    (72.30, 29.0), (84.00, 30.0),     # the swim
    (85.26, 30.0), (87.30, 36.0),     # walk into Europe
    (87.76, 36.0), (89.90, 38.0),     # -> Calais
    (89.90, 38.0), (93.00, 39.0),     # channel swim
    (93.52, 39.0), (95.50, 40.0), (99.00, 41.0),   # Dover -> London -> Hull
    (112.0, 41.0),
]
