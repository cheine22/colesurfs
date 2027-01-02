# CSC2: forecasting what two buoys will read, from every run of two wave models

<p class="lede">Methods of the model in service · {{model_name}} · trained {{trained_date}} · colesurfs</p>

{{provisional}}

<div class="abstract" markdown="1">
<div class="k">ABSTRACT</div>

CSC2 forecasts the primary swell that two buoys will report, NY Harbor Entrance (NDBC 44065) and Block Island Sound (44097), every three hours out to ten days, and states for each hour the probability that the buoy's reading will fall within **±{{tol_t}} s** of the forecast period and **±{{tol_h}} ft** of the forecast height. It is built on the two wave models the site already shows, EURO and GFS, but it does not treat a forecast hour as one number from each. Each model carries several wave systems at a buoy at once; CSC2 pairs the systems the two models agree on, treats every system as a candidate for what the buoy will report, and learns from the buoys' own record which candidate that will be and how the buoy will read it. Around each candidate it reads the rest of the run, the runs before it, both models' wind along the coast, a description of the storm behind the swell, and what a chain of {{n_nodes}} buoys from the Gulf of Maine to the Caribbean recorded against each model while the swell was still on its way.

On the most recent {{holdout_days}} days, forecast by a model trained only on what came before them, **{{holdout_hit_csc2}}** of CSC2's forecast hours landed inside the tolerance, against {{holdout_hit_euro}} for EURO's primary swell and {{holdout_hit_gfs}} for GFS's. A large part of that gain comes from a property of the buoys, not of the ocean: they report period on a coarse lattice, and a forecast placed with the lattice in mind verifies far more often than one that is merely close on average.
</div>

## 1. The problem

### 1.1 What is forecast

The quantity is the one the dashboard shows at a buoy: the **primary swell**, the wave system carrying the most energy (H²·T) in the buoy's spectrum once the spectrum is split into systems, with its significant height H (ft), peak period T (s) and direction D (degrees true, from). The secondary swell, the next system by energy, is forecast as well and scored separately.

A forecast is issued for each 00Z and 12Z **cycle**, when that cycle's GFS and ECMWF runs and the EURO wave bulletin are out, for every third hour from +12 h to +240 h. The first twelve hours are left to the buoy: by the time a cycle can be issued they are mostly in the past.

### 1.2 What counts as accurate

A forecast hour **verifies** when the buoy's primary swell reads within ±{{tol_t}} s of the forecast period *and* within ±{{tol_h}} ft of the forecast height. Every score in this document is the share of forecast hours that verify. The **confidence** attached to a forecast is the model's estimate of that same probability for that hour.

The test is strict, and mostly because of period. Two facts set the ceiling:

- **The buoy reports period on a lattice.** A partition's period is the centre of the spectral band holding its peak, and the bands are coarse: at NY Harbor Entrance the reportable periods near ten seconds are 8.3, 9.1, 10.0, 10.8 and 11.4 s; at Block Island Sound, 9.1, 10.0, 10.5, 11.1 and 11.8 s. Neighbouring lattice values are 0.6 to 1.2 s apart, so a ±0.75 s window holds one value, or two if it is centred between them.
- **The buoy does not agree with itself for long.** The primary swell three hours later is inside the tolerance of the current one only {{persist_44065}} of the time at NY Harbor Entrance and {{persist_44097}} at Block Island Sound. The reading hops between lattice values, and when two systems carry similar energy the label "primary" moves between them.

So a forecast that verifies half the time is doing about as well as the buoy's last reading does three hours later.

### 1.3 Where the two models stand

Scored the same way, each model's own primary swell, as the dashboard displays it, verifies on roughly three hours in ten over all leads, and on roughly four in ten inside two days (the EURO and GFS columns of Tables 1 and 2). Both run short on period for long-period swell, by about a second at 11 to 13 s, and EURO runs long at the shortest periods.

One more reference is needed to read any long-range score honestly. A forecast that said the same thing every hour, the one period and height that verify most often at that buoy, would also verify fairly often:

{{table:typical}}

That is not a forecast of anything, but it is the floor: a ten-day forecast that verifies less often than the flat one carries no usable information about the buoy's reading at that range. Both raw models fall below it beyond about a week. § 7 shows where CSC2 sits against it.

## 2. Data

### 2.1 The two wave models

**EURO** is the Copernicus Marine global wave analysis and forecast (`cmems_mod_glo_wav_anfc_0.083deg_PT3H-i`: Météo-France's MFWAM at 1/12°, driven by ECMWF IFS winds). It publishes two bulletins a day, each reaching ten days, with the sea split into two swell partitions and a wind sea. Its partition periods are mean periods (Tm01) and are multiplied by 1.20 to stand for peak period, as everywhere on the site. Past bulletins are not kept by Copernicus; the archive used here is every 00Z bulletin since 2025-04-28 recovered from Google Earth Engine's copy of the product, and both daily bulletins since 2026-04-21 from the site's own logger.

**GFS** is NOAA's GFS-Wave (WAVEWATCH III inside the GFS), with three swell partitions and a wind sea. The dashboard reads it through Open-Meteo at 0.25°. CSC2 reads the same runs from NOAA's own files on the model's Atlantic grid (`gfswave.atlocn.0p16`, 0–55°N, 100–50°W, 1/6°), because one such file per forecast step holds every partition and the 10 m wind over the whole western Atlantic, and NOAA keeps every run since the model's current version went into service on 2021-03-23. At the two buoys the two sources verify equally often; the comparisons in § 7 use the dashboard's values for "GFS", since that is what a reader of the site sees.

Both models pass through the dashboard's own rules before anything else is done: a partition under 5 s or without height is dropped, and the rest are ranked by H²·T with the wind sea competing on the same terms as the swells.

There are {{n_cycles_paired}} cycles in the training table for which both models exist (the **paired era**, from {{paired_from}}), and {{n_cycles_gfs_only}} earlier GFS-only cycles.

### 2.2 Wind and pressure

The 10 m wind comes from the models that force the two wave models: the GFS wind as GFS-Wave itself carries it on the Atlantic grid, and the ECMWF IFS wind from ECMWF's open data at 0.25°. Sea-level pressure comes from the same ECMWF files and from NCEP's 1° GFS files. Each run is stored at the sample points of § 2.3 and on a 1° lattice of the basin.

### 2.3 The buoys

The truth is the buoy's spectrum, decomposed exactly as the dashboard decomposes it: local maxima of the spectral density above 0.005 m²/Hz are peaks; neighbouring peaks are merged into one system when they come from within 35° of each other, their frequencies are within a factor of 1.5, and the valley between them stays above 70% of the smaller peak; each system takes the bands out to the valleys on either side, its height is 4√m₀ of those bands, its period is the centre of its peak band and its direction is that band's. Systems under 0.2 ft or 5 s are dropped and the two with the most H²·T are the primary and secondary swell. For a valid time the reading used is the one nearest to it, within 35 minutes.

Besides the two targets, the model reads a **chain** of {{n_nodes}} buoys, chosen from 44 candidates for their record: each reported on at least 93% of the hours from 2025-04-28 to 2027-01-02.

| Stretch | Buoys |
|---|---|
| Gulf of Maine and the northeast shelf | Boston (44013), Jeffrey's Ledge (44098), Georges Bank (44011), Nantucket (44008) |
| New Jersey to Cape Hatteras | Barnegat (44091), Virginia Beach (44014), Diamond Shoals (41025) |
| The Carolinas to Florida | Frying Pan Shoals (41013), Edisto (41004), Canaveral (41009) |
| Offshore and the tropics | South Bermuda (41049), East Bahamas (41046), NE Puerto Rico (41043), NE St. Martin (41044), Caribbean Valley (42060) |

Buoys passed over for their record include Canaveral East (47% of hours), NE Bahamas (59%), West Bermuda (31%), East Hatteras (38%) and Long Island (58%). Both models' forecasts are archived at every chain buoy, so a buoy that goes quiet costs the model that buoy's readings, not the forecasts there.

Wind is sampled at 38 points along the coast: each of the site's labelled spots on Long Island, in Rhode Island, on Block Island, in New Jersey and Massachusetts, and added points from Sandy Hook to Palm Beach. Each is read at the spot and again 12 km out to sea along the beach's seaward bearing, because a model cell on a beach is part land and the two models draw that line differently.

### 2.4 What is known when

Every input to a forecast was in hand when its cycle was issued: the cycle's own runs, older runs, and buoy readings up to six hours after the cycle's nominal time (a cycle is issued nine to ten hours after it). For a quantity wanted at a time before the run began (the wind a day before the valid time of a +12 h forecast, say) the value comes from the first hours of the newest earlier run that has it.

## 3. From runs to candidates

<figure markdown="0">
<svg viewBox="0 0 660 250" class="dg" role="img" aria-label="The pipeline from model runs and buoy readings to a forecast">
  <rect x="6" y="10" width="150" height="34" rx="6"/><text x="16" y="31">EURO runs</text>
  <rect x="6" y="52" width="150" height="34" rx="6"/><text x="16" y="73">GFS-Wave runs</text>
  <rect x="6" y="94" width="150" height="34" rx="6"/><text x="16" y="115">ECMWF, GFS wind</text>
  <rect x="6" y="136" width="150" height="34" rx="6"/><text x="16" y="157">buoy readings</text>
  <rect x="196" y="52" width="136" height="76" rx="6"/><text x="206" y="74">candidate systems</text><text class="s" x="206" y="90">partitions of both models,</text><text class="s" x="206" y="103">matched in period and</text><text class="s" x="206" y="116">direction</text>
  <rect x="196" y="136" width="136" height="34" rx="6"/><text x="206" y="151">context</text><text class="s" x="206" y="163">run · wind · storm · chain</text>
  <rect x="372" y="20" width="130" height="50" rx="6"/><text x="382" y="40">1 · fusion</text><text class="s" x="382" y="55">how big, from where</text>
  <rect x="372" y="84" width="130" height="50" rx="6"/><text x="382" y="104">2 · placement</text><text class="s" x="382" y="119">where the period lands</text>
  <rect x="372" y="148" width="130" height="50" rx="6"/><text x="382" y="168">3 · bands</text><text class="s" x="382" y="183">the 80% range</text>
  <rect class="hl" x="540" y="70" width="112" height="78" rx="6"/><text x="550" y="92">forecast</text><text class="s" x="550" y="108">H, T, D</text><text class="s" x="550" y="121">confidence</text><text class="s" x="550" y="134">range</text>
  <path d="M156 27 H176 V80 H196"/><path d="M156 69 H196"/><path d="M156 111 H176 V153 H196"/><path d="M156 153 H196"/>
  <path d="M332 90 H352 V45 H372"/><path d="M332 90 H352 V109 H372"/><path d="M332 153 H352 V109"/>
  <path d="M437 70 V84"/><path d="M437 134 V148"/>
  <path d="M502 109 H540"/><path d="M502 173 H520 V130 H540"/>
  <path d="M81 170 V222 H437 V198" stroke-dasharray="4 3"/><text class="s" x="180" y="238">the readings are also the truth every stage is trained against</text>
</svg>
<figcaption><strong>Figure 1.</strong> From the archives to a forecast. The buoy readings enter twice: as inputs (what the chain and the target read before the cycle was issued) and as the truth each stage learns from.</figcaption>
</figure>

### 3.1 Wave systems

At a buoy, cycle and valid hour, EURO offers up to three systems (two swells and the wind sea) and GFS up to four. A EURO partition and a GFS partition are taken to be **the same system** when their periods are within 2.0 s and their directions within 50°; pairs are formed greedily from the closest. What results is a short list of **candidate systems** for the hour, each seen by both models or by one, ordered by energy. There are {{cand_per_hour}} on average, and {{both_share}} of them are seen by both models.

The unit of the training table is the candidate, not the hour: {{n_candidates}} candidates over {{n_hours}} forecast hours.

### 3.2 Which candidate the buoy reported

For every hour with a reading, the buoy's primary swell is assigned to the candidate nearest it in period, provided one is within 2.0 s in either model and within 70° in direction; the secondary swell is then assigned among the candidates left. In the paired era some candidate matches the buoy's primary on {{matched_share}} of hours, and it is the most energetic candidate on only {{matched_is_top_share}} of those. That gap, and the hours with no match at all, are what the model's second stage is there to learn.

## 4. What the model reads

Every candidate carries {{n_features}} inputs. They fall into ten families. The first three describe the system and are always present; the rest are the context the earlier CSC2 never saw.

| Family | What it holds |
|---|---|
| The system | Each model's height, period, direction, wind-sea flag and rank for the system, its share of the model's total energy, whether both models have it and how they differ, its steepness, and how it compares with the strongest other system in the hour |
| Lead, season, hour | Lead time; day of year and Eastern hour of day as sine and cosine; which buoy |
| The run | The same system three and six hours either side in the same run (its rate of growth and of period change, and on how many of those hours it exists at all); and the run's primary swell over the ±24 h around the hour: its peak, the hours to that peak, the fraction of the peak reached, how long the event stays above 60% of its peak, and the rise over the last 12 h |
| The runs before | The same system in the runs issued 12 and 24 h earlier, for the same valid hour: how far height and period have moved, and whether the system was there at all |
| Wind | Both models' 10 m wind at the buoy now and averaged over the 6 h and the 6–24 h before: speed, direction, the component blowing the way the system travels, the 6 h change and turn, and the two models' difference; and for seven stretches of coast from Massachusetts to Florida the mean wind just offshore and how much of it blows onshore |
| The storm | Per model, the fetch aimed at the buoy (§ 4.1) and the basin's strongest wind and deepest low, with their positions, a day before the valid hour; how fast the low deepened and moved over the previous day; and the two models' differences on all of it |
| The chain | Per model, what the system looked like at the chain buoys it had to pass, at the hour it would have passed them, and how the buoys' readings there compare with the model (§ 4.2) |
| The buoy's last day | The target's reading when the cycle is issued, its change over 24 h, how close the candidate is to what is in the water now, and how each model's newest runs have scored against the buoy over the last seven readings |

The patterns the model was built to find map onto these families as follows.

| Pattern | Where the model can see it |
|---|---|
| Pace of storm development | Growth of the fetch in the two days before its peak; deepening rate of the low; the system's own rate of growth in the run |
| Season | Day of year |
| Duration of the swell | Length of the event around the hour in each run; for how long the fetch stayed above half its peak |
| Size of the fetch | Area of the basin blowing at the buoy at 10 m/s or more; the three fetch energies |
| Local wind | Wind at the buoy and the onshore component along each stretch of coast, in both models |
| Period and size of the swell | The system's own period, height, steepness and energy share |
| Lead time | Lead, directly |
| Where the storm forms | Distance and bearing of the fetch; position of the strongest wind and of the deepest low |

### 4.1 The fetch aimed at a buoy

For each run and step, the wind on the 1° lattice is reduced, for each target, to what that buoy could receive. A cell counts for a buoy when the straight line between them stays on water in the wave model's own land mask (97% of the way), which removes what Long Island, Cape Cod, the Bahamas and the Antilles shadow. At a visible cell with wind **u**, the component blowing from the cell toward the buoy is

`u₊ = max(u · ê, 0)`

with ê the unit vector from the cell to the buoy. Three **fetch energies** sum `area × u₊² ÷ distance` over the visible cells nearer than 600 km, between 600 and 1,600 km, and beyond, with the distance held at no less than 300 km. The **fetch area** is the area with u₊ ≥ 10 m/s; its **position** is the u₊²-weighted mean distance and bearing of the cells with u₊ ≥ 8 m/s.

Waves from the three ranges take different times to arrive, so at a valid hour the model is given the largest near-range energy of the previous 24 h, the largest mid-range energy from 12 to 72 h before, and the largest far-range energy from 36 to 144 h before, together with when the total peaked, how much it grew in the day or two before that, and the area, strength and position of the fetch at its peak. The fetch's bearing is also compared with the candidate's own direction.

### 4.2 Reading the chain

A swell of period T travels at the deep-water group speed, `c = gT ÷ 4π ≈ 0.78·T m/s` (28 km/h at 10 s, 39 km/h at 14 s). For a candidate of period T arriving from direction D, a chain buoy at distance d and bearing β from the target lies upstream to the extent that β points along D; it is given the weight `cos²(β − D)`, and none at all more than about 77° off. The hour the candidate's energy passed that buoy is `d ÷ c` before the valid hour: about 22 hours from Diamond Shoals to NY Harbor Entrance at 10 s, about two and a half days from NE Puerto Rico at 14 s.

At that earlier hour each model's partition at the chain buoy nearest T in period (within 2.5 s) is looked up. The weighted means over the chain give, per model, the system's height and period **upstream** and how much it has decayed on the way. Where the earlier hour is already in the past when the cycle is issued, the buoy's own reading is there too, and the model is given the weighted **error** of each wave model against it: how far off in height (as a log ratio) and in period each was, on this same swell, before it arrived.

That last quantity is the most direct use of the instruction this model was built on: judge each run against what the buoys recorded, along the whole path and not only at the destination.

## 5. The model

Three stages, each a set of gradient-boosted decision trees (LightGBM). Trees were chosen over a neural network for the size of the data: the table is large in rows but small in independent storms, and boosted trees with many inputs, missing values (a EURO run that is not in, a buoy that is down) and no tuning of scale are the better-behaved choice at that size.

### 5.1 Stage 1: fusion

*Given that this candidate is what the buoy will report, how big will the buoy read it, and from where?*

Trained on the candidates a buoy's primary or secondary swell was matched to (§ 3.2), with the secondary's rows at 0.6 weight. The height target is `log((H_buoy + 0.3) ÷ (H_ref + 0.3))`, with H_ref the mean of the two models' heights for the system; three quantile regressions (10%, 50%, 90%) give the fused height and its spread. Direction is a median regression of the signed angular difference from the models' mean direction.

### 5.2 Stage 2: placement

*Where will the buoy's primary period land, relative to this candidate?*

This stage is a classifier over twelve classes, trained on **every** candidate of every hour with a reading, matched or not:

- nine half-second bins of `T_buoy − T_ref`, from −2.25 s to +2.25 s, where T_buoy is the period of the buoy's primary swell and T_ref the mean of the models' periods for the candidate;
- two open bins beyond them, which hold the hours the buoy reported some other system;
- and one class for "the height misses": the buoy's primary is more than {{tol_h}} ft from the candidate's fused height, whatever its period did.

Three neighbouring bins span exactly the ±{{tol_t}} s tolerance. So for a candidate, the sum of the model's probabilities over three neighbouring inner bins is the probability that a forecast placed at the middle of those bins, with the fused height, verifies on both counts. The **best window** of a candidate is the three-bin window with the largest sum.

The forecast for the hour is the candidate with the best window of all: its period is placed at the middle of that window (anywhere from 1.5 s below to 1.5 s above the models' period, in half-second steps), its height and direction are stage 1's.

Two things follow from building it this way. The period is not an average of anything: it is put where the buoy's lattice makes a reading most likely, which is often between two lattice values and deliberately not on the model's own number. And the choice among systems, the correction of period, and the probability of verifying all come out of the same twelve numbers, so they cannot disagree with each other.

The **secondary swell** is the best remaining candidate whose placed period is more than 1.5 s from the primary's.

### 5.3 Confidence

The best window's probability is a raw score: it is the largest of several estimates, which flatters it. It is passed through an isotonic (monotone, piecewise-constant) map fitted on out-of-fold forecasts, from the raw score to the share that actually verified. The result is the confidence shown on the page. § 7.3 checks it.

### 5.4 Stage 3: the 80% range

The band drawn on the chart is not derived from stages 1 and 2. It is learned from the forecasts' own errors: quantile regressions (10% and 90%) of `reading − forecast`, for period and for height, on the out-of-fold forecasts, given the lead, the raw score, the score of the runner-up candidate, how many candidates the hour had, the forecast itself, the spread of the fused height, the buoy and the season. One factor per lead bucket then widens or narrows the band until it holds 80% of the out-of-fold readings. A band is therefore wide exactly where the forecast has been wrong before: at long leads, in hours with two close contenders, and when the score is low.

### 5.5 Learner settings

| Stage | Objective | Trees | Leaves | Rate | Smallest leaf | Inputs per tree | Rows per tree |
|---|---|--:|--:|--:|--:|--:|--:|
| Fusion | quantile (height), L1 (direction) | 350 each | 31 | 0.05 | 150 | 60% | 80% |
| Placement | 12-class softmax | 220 per class | 31 | 0.08 | 300 | 40% | 50% |
| Bands | quantile | 200 each | 15 | 0.05 | 400 | all | all |

## 6. Training and validation

### 6.1 Blocks of time, never rows

Forecasts for neighbouring hours, and from neighbouring cycles, describe the same waves. A random split would let the model see the answer to a test hour in the hour beside it. Every split here is therefore by **valid time**: the paired era is cut into seven contiguous blocks, and the stages that score a block are trained on everything outside it, less a three-day embargo on either side.

Stage 2 and stage 3 take the output of the stage before them as input. To keep that honest they are trained on the earlier stage's **out-of-fold** output: what stage 1 said about each candidate when it had not seen that candidate's block.

### 6.2 The held-out season

The last block is the most recent {{holdout_days}} days, from {{holdout_from}}. Nothing that scores it was trained on anything later than three days before it begins, so it is the model's record on a season it had not seen, forecast as it would have been at the time. It is the number to trust. The six earlier blocks are ordinary blocked cross-validation, each forecast by a model that saw the other five (but never the held-out season); they cover every season and are the number to use for comparing one design with another.

After scoring, the model that goes into service is refitted on every row.

### 6.3 The GFS-only years

The paired era holds two hurricane seasons and not quite two winters. GFS-Wave's own runs go back a further four years. Those years cannot teach anything about EURO or about agreement between the two, but they can teach how GFS's errors depend on season, storm, wind and lead. They enter training as candidates with every EURO input missing (00Z cycles at six-hourly leads, so that they inform without outweighing), they are never scored, and they are kept only if the paired-era blocks score better with them than without. {{deep_verdict}}

### 6.4 Retraining

The whole procedure reruns on the first of each month. Each run writes its scores beside the model, and this page is filled from the report of the model in service: the tables and figures below are that model's, not a snapshot from when the text was written.

## 7. Results

All figures are for {{model_name}}.

### 7.1 The held-out season

<figure markdown="0">{{figure:lead}}
<figcaption><strong>Figure 2.</strong> Share of forecast hours inside the tolerance on the held-out season, by lead, both buoys together. The dashed line is the flat typical-swell forecast of § 1.3.</figcaption>
</figure>

**Table 1.** Forecast hours inside the tolerance, held-out season ({{holdout_n}} hours on which all three made a forecast).

{{table:holdout_by_lead}}

{{table:holdout_by_buoy}}

{{table:holdout_errors}}

### 7.2 Cross-validation

**Table 2.** The same, over the six earlier blocks ({{cv_n}} hours).

{{table:cv_by_lead}}

{{table:cv_errors}}

### 7.3 Is the confidence honest?

<figure class="narrow" markdown="0">{{figure:reliability}}
<figcaption><strong>Figure 3.</strong> Held-out forecasts sorted by stated confidence into ten equal groups: the confidence stated against the share that verified. On the diagonal, a stated 40% verifies 40% of the time.</figcaption>
</figure>

On the held-out season the 80% range for period held {{band_t}} of readings (median width {{band_t_width}} s) and the range for height {{band_h}} (median width {{band_h_width}} ft).

### 7.4 What each family of inputs is worth

Two views. The first is what the fitted model leans on: each family's share of the total gain of the splits made on its inputs, per stage.

{{table:importance}}

The second is what is lost without it: the model refitted with one family removed and scored on the held-out season. These refits use one split and fewer trees than the model in service, so compare them with their own first row and not with Table 1.

{{table:ablation}}

The two need not agree. Families overlap (the chain and the storm describe the same weather), so removing one often costs little because another covers for it, while the model in service still leans on both.

### 7.5 The secondary swell

On the {{secondary_n}} held-out hours where the buoy reported a secondary swell and all three offered one, CSC2's verified on {{secondary_hit}}, EURO's second-ranked partition on {{secondary_euro}} and GFS's on {{secondary_gfs}}. It is a harder target than the primary: the buoy's secondary is often a small system near the decomposition's floor, and no stage is trained for it directly; it is the best of the candidates the primary did not take.

## 8. In operation

A job on the server runs several times a day. It finds the newest cycle whose GFS and ECMWF runs are published; downloads that cycle's field files; fetches the EURO bulletin at the targets and the chain; refreshes the chain's readings; builds the cycle's candidates; runs the model in service; and writes the forecast the page draws. It then keeps the forecast and re-scores every kept forecast the buoys have since answered, which is the "live" record on the page. The page itself computes nothing and fetches nothing from outside; it reads those files.

If an input is late the cycle is not guessed at: the previous forecast stays up, marked with its age, and the job tries again at its next hour. If the EURO bulletin is the missing piece, the forecast is made from GFS alone and says so; the EURO inputs are simply absent, as they are for every GFS-only year the model trained on.

## 9. Limits

- **Few storms.** {{n_hours}} hours is a large table, but the paired era contains on the order of a hundred and fifty distinct swell events and two hurricane seasons. What the model has learned about hurricane swell with both models in view rests on a handful of storms.
- **The lattice cuts both ways.** Placing the period for the buoy's lattice is most of the gain over the raw models, and it is a gain in agreement with the buoy's way of reporting, not in knowledge of the ocean. A buoy that changed its spectral bands would need the model refitted.
- **Two sources of truth at Block Island Sound.** Its archive is decomposed from the Coastal Data Information Program's spectra, and its live readings from NDBC's redistribution of them, whose bands differ slightly. The model is trained mostly on the first and verified live on the second.
- **A system-following forecast.** The forecast always follows a wave system one of the models carries. At long range the flat typical-swell forecast of § 1.3 can verify more often than any system the models offer; CSC2 does not fall back to it, because a forecast that says "the usual" on the day a swell is on the charts would hide the one thing worth seeing. The confidence is where that uncertainty is reported, and the page draws the floor beside it.
- **EURO's past at the chain is half there.** Before 2026-04-21 only the 00Z EURO bulletin exists, and at the chain buoys none of the 12Z bulletins before this model's first cycle. Those inputs are missing for those cycles in training and present in operation.
- **Models change.** An upgrade to either wave model shifts its errors. The monthly retrain follows such a shift only as fast as new cycles accumulate.

## 10. Reproducing it

Everything is in `csc2/`. The archives are rebuilt from public sources:

```
python -m csc2.fields gfs      --start 2021-03-23    # GFS-Wave, Atlantic grid
python -m csc2.fields ecmwf    --start 2025-04-24    # ECMWF wind and pressure
python -m csc2.fields gfs_msl  --start 2021-03-23    # GFS pressure
python -m csc2.gee_backfill --nodes                  # EURO bulletins at the chain
python -m csc2.ndbc_spectral_backfill --nodes        # the chain's readings
python -m csc2.train --ablate                        # table, cross-fit, report, model
python -m csc2.cycle                                 # one forecast cycle
```

| Module | Role |
|---|---|
| `nodes` | The targets, the chain, the wind points |
| `fields`, `store` | Per-run field files; the same as arrays, with the storm descriptors of § 4.1 |
| `dataset` | Readers for the swell archive and the buoy readings |
| `features` | Candidate systems and their inputs (§ 3, § 4) |
| `model` | The three stages, scoring, cross-fitting, calibration (§ 5, § 6) |
| `train` | The monthly retrain and its report (§ 7) |
| `cycle` | A forecast cycle and the record of kept forecasts (§ 8) |
| `report` | What this page and `/csc` show |
