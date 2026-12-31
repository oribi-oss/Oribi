# Changelog

All notable changes to Oribi are recorded here.

## 0.5.1 — 2026-12-31

### Fixed

- Correct measure and additivity inference, including declared coordinates, pooled-mean weights, and SQL aggregation and identifier handling. ([#339](https://github.com/oribi-oss/Oribi/pull/339), [#353](https://github.com/oribi-oss/Oribi/pull/353), [#354](https://github.com/oribi-oss/Oribi/pull/354))
- Preserve numeric and temporal precision in profiles and exports, and require exact distinct counts for single-column partition keys. ([#340](https://github.com/oribi-oss/Oribi/pull/340), [#345](https://github.com/oribi-oss/Oribi/pull/345), [#351](https://github.com/oribi-oss/Oribi/pull/351))
- Keep nested text and small samples out of default evidence exports, and detach mutable samples from the source data. ([#343](https://github.com/oribi-oss/Oribi/pull/343), [#355](https://github.com/oribi-oss/Oribi/pull/355), [#357](https://github.com/oribi-oss/Oribi/pull/357), [#359](https://github.com/oribi-oss/Oribi/pull/359))
- Preserve literal report labels and character references, and keep multiline labels and sample values on one line. ([#341](https://github.com/oribi-oss/Oribi/pull/341), [#342](https://github.com/oribi-oss/Oribi/pull/342))
- Handle array-valued index labels, sparse object columns, empty grain names, and dataclass types consistently. ([#348](https://github.com/oribi-oss/Oribi/pull/348), [#350](https://github.com/oribi-oss/Oribi/pull/350), [#352](https://github.com/oribi-oss/Oribi/pull/352))

Thanks to Dillon Rodriguez, Akshat Mishra, Kesh., Tira, Fkalsasx, Ayush Yadav, and Mert Buğra Filinta for their contributions.

## 0.5.0 — 2026-12-07

### New features

- Report evidence-qualified numeric semantic types for coordinates, counts, identifiers, and summary statistics, independently of broad column roles. Accept source declarations through DataFrame metadata. ([#312](https://github.com/oribi-oss/Oribi/pull/312))
- Validate source-declared part-to-whole relationships and ratios of counts over complete, disjoint partitions. ([#310](https://github.com/oribi-oss/Oribi/pull/310))
- Accept source declarations for cumulative, snapshot, non-additive, and uncertain measures. ([#316](https://github.com/oribi-oss/Oribi/pull/316))

### Improvements

- Keep unverified named keys visible in grain evidence, including duplicate and missing counts. ([#313](https://github.com/oribi-oss/Oribi/pull/313))
- Qualify aggregation guidance for repeated entity measures, labeled running totals corroborated by time order, and possible repeated measurements at the same timestamp. ([#319](https://github.com/oribi-oss/Oribi/pull/319), [#325](https://github.com/oribi-oss/Oribi/pull/325), [#262](https://github.com/oribi-oss/Oribi/issues/262))
- Validate composite partitions for pooled means and recognize coordinate names that include degree units. ([#321](https://github.com/oribi-oss/Oribi/pull/321), [#309](https://github.com/oribi-oss/Oribi/pull/309))

### Bug fixes

- Withhold inferred ratios for non-finite inputs, possible integer accumulator overflow, or disjoint entity populations. Explain differences in row and entity coverage. ([#320](https://github.com/oribi-oss/Oribi/pull/320), [#322](https://github.com/oribi-oss/Oribi/pull/322), [#323](https://github.com/oribi-oss/Oribi/pull/323))
- Preserve precision in object-backed Decimal profiles and in serialized long and subnanosecond NumPy durations. ([#324](https://github.com/oribi-oss/Oribi/pull/324), [#311](https://github.com/oribi-oss/Oribi/pull/311), [#318](https://github.com/oribi-oss/Oribi/pull/318))

### Compatibility

- Oribi continues to support Python 3.10–3.14 and pandas 1.5.3 or newer, below 4. Dictionary and JSON exports keep schema version 2 and add numeric semantic type and evidence fields.

### Documentation

- Add the Oribi explainer video and document new source declarations and aggregation guidance. ([#326](https://github.com/oribi-oss/Oribi/pull/326))

Thanks to Abdul Taufeeq, Dillon, Akshat Mishra, maoji-y, and Abdul Samhoon for their contributions, and to pinelliazz for investigating temporal-grain ambiguity and identifying the independent-observation counterexample.

## 0.4.0 — 2026-12-03

### Added

- Accept source-declared group statistics through `DataFrame.attrs["oribi_summary_statistics"]`. Recommend pooled means when comparable group means have valid denominators and disjoint groups, and recommend bounds for comparable group minima and maxima. ([#303](https://github.com/oribi-oss/Oribi/issues/303))
- Add a profile-to-chart example using Matplotlib. ([#188](https://github.com/oribi-oss/Oribi/issues/188), [#196](https://github.com/oribi-oss/Oribi/issues/196))

### Changed

- Qualify totals when observation grain is unknown. Keep positional row numbers available as candidate keys while requiring independent evidence for an estimated grain. ([#304](https://github.com/oribi-oss/Oribi/issues/304), [#302](https://github.com/oribi-oss/Oribi/issues/302))
- Qualify aggregation guidance for grouped summaries, balance snapshots, power factors, geographic coordinates, and temperatures. Withhold additive totals for those measures where appropriate. ([#295](https://github.com/oribi-oss/Oribi/issues/295), [#303](https://github.com/oribi-oss/Oribi/issues/303), [#238](https://github.com/oribi-oss/Oribi/issues/238), [#248](https://github.com/oribi-oss/Oribi/issues/248), [#258](https://github.com/oribi-oss/Oribi/issues/258), [#265](https://github.com/oribi-oss/Oribi/issues/265), [#259](https://github.com/oribi-oss/Oribi/issues/259), [#267](https://github.com/oribi-oss/Oribi/issues/267), [#270](https://github.com/oribi-oss/Oribi/issues/270), [#300](https://github.com/oribi-oss/Oribi/issues/300))
- Warn when inferred SQL metrics can include infinite measure values that finite summaries omit. Prioritize warnings in compact reports and keep skipped grain-check caveats with metric SQL. ([#278](https://github.com/oribi-oss/Oribi/issues/278), [#285](https://github.com/oribi-oss/Oribi/issues/285), [#211](https://github.com/oribi-oss/Oribi/issues/211), [#212](https://github.com/oribi-oss/Oribi/issues/212), [#242](https://github.com/oribi-oss/Oribi/issues/242), [#249](https://github.com/oribi-oss/Oribi/issues/249))
- Omit small-sample standard deviations from default exported evidence while retaining them in local and opt-in output. ([#233](https://github.com/oribi-oss/Oribi/issues/233), [#247](https://github.com/oribi-oss/Oribi/issues/247))

### Fixed

- Preserve Arrow Decimal precision during standard-deviation calculation on pandas 2.0–2.3. On pandas 1.5.3, match sparse object booleans to their dense equivalents and reject fractional Arrow identifiers. ([#308](https://github.com/oribi-oss/Oribi/pull/308))
- Disclose per-entity averages whose denominators include entities without observed measures. Exclude unassigned entities from metric numerators and deduplicated averages, and report dependencies on determinant and grouping columns. ([#271](https://github.com/oribi-oss/Oribi/issues/271), [#301](https://github.com/oribi-oss/Oribi/issues/301), [#199](https://github.com/oribi-oss/Oribi/issues/199), [#201](https://github.com/oribi-oss/Oribi/issues/201), [#218](https://github.com/oribi-oss/Oribi/issues/218), [#192](https://github.com/oribi-oss/Oribi/issues/192), [#220](https://github.com/oribi-oss/Oribi/issues/220))
- Avoid integer accumulator overflow in inferred per-entity averages by promoting inputs before summation. Add a caveat when float64 engines such as SQLite can lose integer precision. ([#241](https://github.com/oribi-oss/Oribi/issues/241), [#305](https://github.com/oribi-oss/Oribi/issues/305))
- Withhold row-level measure ratios with no paired observations and distinguish skipped checks from measured zero overlap. Apply missing-parent ratio caveats only when parent IDs are missing. ([#240](https://github.com/oribi-oss/Oribi/issues/240), [#256](https://github.com/oribi-oss/Oribi/issues/256), [#227](https://github.com/oribi-oss/Oribi/issues/227), [#230](https://github.com/oribi-oss/Oribi/issues/230))
- Name freight-only and refund-only per-order metrics after the measured component and preserve average order value for explicit order revenue. ([#257](https://github.com/oribi-oss/Oribi/issues/257), [#264](https://github.com/oribi-oss/Oribi/issues/264), [#277](https://github.com/oribi-oss/Oribi/issues/277), [#284](https://github.com/oribi-oss/Oribi/issues/284))
- Preserve quoted SQL identifiers, including trailing newlines, in metric SQL and rendered reports. ([#183](https://github.com/oribi-oss/Oribi/issues/183), [#193](https://github.com/oribi-oss/Oribi/issues/193), [#197](https://github.com/oribi-oss/Oribi/issues/197), [#236](https://github.com/oribi-oss/Oribi/issues/236), [#244](https://github.com/oribi-oss/Oribi/issues/244))
- Count only complete pairs for composite-key collisions and base directional relationship support on rows with both values. Prefer an independently unique native timestamp to redundant timestamp composites, show estimated grain for empty column names, and keep index labels out of column grouping. ([#231](https://github.com/oribi-oss/Oribi/issues/231), [#239](https://github.com/oribi-oss/Oribi/issues/239), [#250](https://github.com/oribi-oss/Oribi/issues/250), [#260](https://github.com/oribi-oss/Oribi/issues/260), [#266](https://github.com/oribi-oss/Oribi/issues/266), [#189](https://github.com/oribi-oss/Oribi/issues/189), [#191](https://github.com/oribi-oss/Oribi/issues/191))
- Preserve date and timestamp roles under identifier-like names, recognize object-backed periods and timedeltas, and keep durations out of keys and entity metrics. Avoid false temporal-gap warnings for repeated event timestamps while keeping shared gaps in aligned panels. ([#198](https://github.com/oribi-oss/Oribi/issues/198), [#273](https://github.com/oribi-oss/Oribi/issues/273), [#280](https://github.com/oribi-oss/Oribi/issues/280), [#243](https://github.com/oribi-oss/Oribi/issues/243), [#194](https://github.com/oribi-oss/Oribi/issues/194), [#213](https://github.com/oribi-oss/Oribi/issues/213), [#272](https://github.com/oribi-oss/Oribi/issues/272), [#299](https://github.com/oribi-oss/Oribi/issues/299), [#261](https://github.com/oribi-oss/Oribi/issues/261), [#269](https://github.com/oribi-oss/Oribi/issues/269))
- Match sparse object columns to their dense equivalents and improve measure inference for object-backed floats, mixed Decimal and integer values, and repeated Arrow decimals. ([#223](https://github.com/oribi-oss/Oribi/issues/223), [#306](https://github.com/oribi-oss/Oribi/issues/306), [#255](https://github.com/oribi-oss/Oribi/issues/255), [#190](https://github.com/oribi-oss/Oribi/issues/190), [#276](https://github.com/oribi-oss/Oribi/issues/276), [#286](https://github.com/oribi-oss/Oribi/issues/286))
- Preserve meaningful means, medians, quartiles, standard deviations, and skewness for extreme floats and large integers. Compute quartiles for Arrow decimals. ([#195](https://github.com/oribi-oss/Oribi/issues/195), [#214](https://github.com/oribi-oss/Oribi/issues/214), [#215](https://github.com/oribi-oss/Oribi/issues/215), [#216](https://github.com/oribi-oss/Oribi/issues/216), [#219](https://github.com/oribi-oss/Oribi/issues/219), [#221](https://github.com/oribi-oss/Oribi/issues/221), [#253](https://github.com/oribi-oss/Oribi/issues/253), [#232](https://github.com/oribi-oss/Oribi/issues/232), [#252](https://github.com/oribi-oss/Oribi/issues/252), [#283](https://github.com/oribi-oss/Oribi/issues/283))
- Preserve small positive cardinality percentages and omit missing labels from one-level MultiIndex distinct counts. ([#298](https://github.com/oribi-oss/Oribi/issues/298), [#224](https://github.com/oribi-oss/Oribi/issues/224), [#229](https://github.com/oribi-oss/Oribi/issues/229))
- Preserve nanosecond precision for NumPy timestamps and durations, export pandas missing samples as null, retain numeric array shapes, and detach sampled arrays from later source mutations. ([#210](https://github.com/oribi-oss/Oribi/issues/210), [#228](https://github.com/oribi-oss/Oribi/issues/228), [#245](https://github.com/oribi-oss/Oribi/issues/245), [#235](https://github.com/oribi-oss/Oribi/issues/235), [#246](https://github.com/oribi-oss/Oribi/issues/246), [#274](https://github.com/oribi-oss/Oribi/issues/274), [#281](https://github.com/oribi-oss/Oribi/issues/281), [#275](https://github.com/oribi-oss/Oribi/issues/275), [#282](https://github.com/oribi-oss/Oribi/issues/282))

### Performance

- Vectorize fixed temporal cadence checks using exact native-unit differences with overflow checks. Preserve gap evidence and local daily calendar handling. ([#263](https://github.com/oribi-oss/Oribi/issues/263), [#268](https://github.com/oribi-oss/Oribi/issues/268))

### Compatibility

- Run the same installed-wheel test matrix in CI and before publishing. It covers Python 3.10–3.14, pandas 1.5.3 through 3.1, and PyArrow. ([#308](https://github.com/oribi-oss/Oribi/pull/308))

### Contributors

Thanks to @Abotboot, @Aadithya-kl, @arpitgoswami, @azmifauzan, @cassiobrito708, @cloudgpuapp, @Crazy-ChenMiLin, @Daytonrad, @Divyanshgupta2580, @fbirds5230, @flipcyde101, @helmipradita, @jamesyshd19-cmyk, @laozhej, @LuciferAksh, @maoji-y, @Medamineelkhattabi, @mejriahmednourallah, @Nabeel-akk, @pinelliazz, @qiaobochi040726-source, @ritanjay, @samhoon000, @Sealdot, @snehaapratap, @swastiktawate, @trippusultan, and @ZeyanAhmadButt.

## 0.3.0 — 2026-11-24

### Added and improved

- Infer evidence-backed analytical metrics in `DatasetContext.metrics`, including entity counts, additive totals, per-entity averages, and ratios. Export metric definitions and SQL with evidence and caveats. (#126)
- Add `DatasetContext.get_column(name)` and allow `ProfileOptions(top_k=0)` to disable top-value sampling. (#99, #101)
- Add categorical value context, constancy evidence, duplicate-check warnings, and a structured indicator for profiles that exceed the exact row limit. Improve numeric role inference and identify more distinct forms of identifier names. (#77, #79, #80, #97, #114)
- Explain aggregation choices in Markdown and compact reports, including why identifiers are unsuitable for sums or averages, when to count distinct entities, and when grouping by dimensions is useful. Preserve cautions for skew, negative values, rates, and unit prices or costs. (#70, #72, #75, #98, #156, #169)

### Fixed

- Preserve every verified one-to-many target in column annotations and compact context, and reserve relationship scan slots for eligible columns. (#117, #131, #147, #153, #176)
- Exclude native elapsed durations from composite keys while preserving datetime keys. Keep near-unique columns eligible for verified composite keys, prevent fallback object counts from verifying keys, and leave grain ambiguous when independent timestamps provide equally strong evidence. (#124, #129, #154, #171, #175, #176)
- Correct metric deduplication when keys have incomplete coverage, keep deduplication caveats alongside SQL, and quote SQL reserved column names. (#145, #151, #173, #174)
- Improve profiling of sparse numbers, nullable integers, decimals, object-backed booleans, pandas periods and intervals, and unhashable index labels. Avoid narrow-dtype overflow and unsupported claims of zero dispersion. (#96, #120, #150, #155, #163, #166, #170, #172, #173)
- Preserve nanosecond datetime bounds and report separate temporal gaps accurately, including local daily schedules across daylight saving. Skip gap detection when timestamp deltas exceed pandas limits. (#116, #121, #122, #139, #167)
- Stabilize top-value ties and detach mutable values nested inside tuple samples. Structured opt-in exports handle extended floats and raise clear errors for circular samples or mapping keys that collide during serialization. (#76, #95, #119, #165, #168)
- Validate profile and compact-report limits, retain useful context when samples exceed the output budget, and render empty or multiline labels and cardinality ratios clearly. (#69, #102, #103, #125, #138, #152, #157)

### Compatibility

- Runtime requirements remain Python 3.10–3.14 and pandas 1.5.3 through 3.x. Structured exports retain schema version `2` and gain analytical metric and profiling fields. Consumers with strict field allowlists should account for the additions. Opt-in structured exports reject mapping-key collisions that could previously overwrite values.

### Documentation and tooling

- Refresh the README and quickstart, including examples for key and grain inspection and for resetting indexes with colliding names. Add Ruff and mypy to CI. (#81, #82, #93, #100, #118, #164)

Thanks to @abhishekrajv7-cmd, @AryanSingh2029, @ashenthefox, @avaldivieso-meraki, @bhuvi-777, @chocolinax, @dev-burnern, @dh1011, @fbirds5230, @flipcyde101, @hnimXgibhut, @IG-ABHINAV, @LuciferAksh, @paulxg12, @samhoon000, @sharmao07, @sudharshan-s-1286, @sundaysebasidian-byte, @swpswpswp, and @TranTrungNhan123 for contributing to this release.

## 0.2.0 — 2026-11-19

### Compatibility

- Dictionary and JSON exports now use schema version `2`. Exports omit sampled cell values and exact bounds by default. Use `include_values=True` for local samples and bounds. Dictionary and JSON exports retain frequency counts. Consumers that parse the previous Markdown or compact context layout should update their parsers.
- `ProfileOptions` validates booleans and integer limits when constructed. Native complex-valued columns raise `InvalidInputError`.

### Added and improved

- Report per-column cardinality, relationships to the observation grain, and one-to-one and one-to-many value mappings. Distinguish exact dependencies from approximate mappings with contradiction and paired-row evidence. Exclude numeric measures from entity grouping inference.
- Report verified unique keys separately from approximate candidates. Colliding or null-bearing key candidates cannot establish grain. Improve role inference for repeated low-diversity codes and numeric columns.
- Profile meaningful pandas indexes separately and improve the Markdown and compact context reports. Compact output retains schema information on wide frames.
- Bound relationship discovery and temporal-gap warnings and examples. Document that the `max_exact_rows` limit includes the boundary for quantiles, composite keys, and observed relationships.
- Warn when a text column has more than 100 distinct values and is not inferred as an identifier.

### Fixed

- Count duplicate indexes consistently with pandas and handle non-string index names and repeated MultiIndex level names.
- Profile real numeric object columns with missing values, exclude infinities from summary moments and quantiles, and preserve exact integer bounds. Keep positional construction of `StatisticsContext` compatible with 0.1.0.
- Exclude unused categories from top values and detach sampled mutable lists and dictionaries from source cells.
- Classify elapsed durations as `duration` and exclude them from single-column key selection. Preserve nanosecond cadences and timezone offsets in temporal output.
- Escape Markdown in column names and opt-in value samples. Show each full analytical warning once.

### Documentation and packaging

- Refresh the README and contributor file map. Validate the wheel and source distribution, test the installed wheel on Python 3.10–3.14, and publish through GitHub Actions when a GitHub Release is published.

## 0.1.0 — Initial release

- Introduce the `oribi` pandas DataFrame profiling API.
- Report column statistics, evidence-backed semantic roles, recommendations, warnings, relationships, candidate keys, and likely grain.
- Add conservative temporal-gap warnings for regular datetime series.
- Provide summary, dictionary, JSON, Markdown, and bounded AI-oriented context output.
