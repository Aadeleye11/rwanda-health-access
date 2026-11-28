# How Far Is Care? Walking Time to Health Centres in Rwanda

**[Open the interactive explorer →](https://aadeleye11.github.io/rwanda-health-access/)**
Place a health centre anywhere in Rwanda and watch who it reaches, computed live in your browser.

[![Each dot is about 500 people, coloured by walking time to the nearest health centre or hospital](figures/explorer_hero.png)](https://aadeleye11.github.io/rwanda-health-access/)

## The health problem

A health centre only helps the people who can get to it. For anyone without a vehicle, how long it takes to walk there
decides how reachable care is, so walking time is a basic measure of access. This project asks three questions:

1. **How many people live more than an hour's walk from a health centre or hospital, and where are they?**
2. **Which districts are worst served, and does that go with terrain, poverty or remoteness?**
3. **If new health centres were built, where would they reach the most people?**

It uses public data only: the WHO/KEMRI list of public health facilities, the Malaria Atlas Project's travel-friction
surfaces, WorldPop population estimates and district boundaries. Every number below comes from the notebooks in this
repository.

## Findings

**1. About 1.47 million people, 11.4% of Rwanda's population, live more than an hour's walk from the nearest public
health centre or hospital.** That is 1,465,470 people, out of 12.8 million. If 56 health centres that appear in
OpenStreetMap but not in the official 2019 list are real, the figure falls to 1,225,826 (9.5%). The true number is
likely in that range. ([notebook 02](notebooks/02_traveltime.ipynb))

**2. They are concentrated in the east.** Eastern Province has 28% of the population but 58% of the people more than an
hour from care. The same five eastern districts (Nyagatare, Kirehe, Bugesera, Kayonza and Ngoma) are the worst served
whether you rank by share of residents or by number of people, and together they hold half of everyone beyond an hour.
In Nyagatare, 34.6% of residents (269,276 people) are more than an hour away. ([notebook 03](notebooks/03_districts.ipynb))

![Share of each district's residents beyond 1 hour's walk](figures/district_share_beyond_1h.png)

**3. Terrain, poverty and remoteness don't explain the pattern; population density might.** Across the 30 districts,
access is not reliably linked to average slope (the worst-served districts are among the flattest), to the 2024 poverty
rate, or to drive time to Kigali. The weak links to poverty and remoteness disappear once Kigali's three districts are
left out. The strongest link, found while exploring rather than planned, is population density: the more thinly
populated a district, the more of its residents are far from care (Spearman ρ = −0.80; −0.72 without Kigali). One
possible explanation is that health centres have been spread by population rather than by distance, which leaves
sparse rural areas with long walks. This is a hypothesis to check against the Ministry of Health's planning rules, not a
finding. ([notebook 03](notebooks/03_districts.ipynb))

**4. Where new centres go matters far more than how many.** A simple algorithm (greedy placement) adds centres one at a
time where each helps most. Ten well-placed centres bring 250,479 people within an hour's walk, about seven times as many
as ten random ones (median 33,945). Fifty bring 725,948, half of everyone currently beyond an hour. The "obvious" rule of
building where the walk is longest does *worse* than random (27,502 people with 50 centres), because the longest walks
are at the edges of forests, parks and lakes where few people live. ([notebook 04](notebooks/04_placement.ipynb))

![Fifty new health centres placed under two goals](figures/placement_animation.gif)

**5. The goal you choose changes the map.** Optimising for *people brought within an hour* and for *total walking time
saved* both send most centres to Eastern Province. But the walking-time goal also puts some in Kigali, where many people
each save a few minutes. Each goal wins on its own measure: 725,948 vs 591,505 people brought within an hour; an average
walk of 31.8 vs 31.4 minutes (35.2 today). Which goal is right is a policy choice, and the explorer lets you try both.
([notebook 04](notebooks/04_placement.ipynb))

**For hospitals, transport matters more than distance.** On foot, 43.7% of residents are more than 2 hours from a
hospital; with a vehicle, almost no one is (5,024 people). The 2-hour threshold echoes the Lancet Commission on Global
Surgery's indicator (the share of people within 2 hours of a facility that can perform caesarean section, laparotomy and
open-fracture treatment). Our hospital list is not verified to offer those procedures, so this is a rough proxy, not that
indicator. ([notebook 02](notebooks/02_traveltime.ipynb))

## How it works

- **Travel time.** Rwanda is a grid of ~1 km cells. Each cell has a walking (or motorised) speed from the Malaria Atlas
  Project's 2020 friction surfaces. The time to the nearest facility is the fastest route through neighbouring cells,
  computed with Dijkstra's shortest-path algorithm from every facility at once ([src/traveltime.py](src/traveltime.py)).
- **Validation.** Our travel times correlate with the Malaria Atlas Project's own published maps at r = 0.94 for walking
  and 0.99 motorised (0.99 and 0.999 more than 10 km from the border). The differences concentrate along the border,
  where their map also counts facilities in neighbouring countries.
- **People.** WorldPop 2020 (UN-adjusted, 1 km) gives the population of each cell, so results are counts of people, not
  areas of land.
- **Placement.** Greedy maximum-coverage. For the coverage goal, greedy is guaranteed to reach at least about 63% of the
  best possible result (Nemhauser, Wolsey & Fisher, 1978). An exact recomputation confirms the shortcut used to make it
  fast ([src/placement.py](src/placement.py)).
- **The explorer** ([docs/](docs/)) runs the same algorithm in JavaScript. Automated tests check that it gives the same
  travel times and the same suggested sites as the Python code ([tests/test_web_engine.py](tests/test_web_engine.py)).

## What this can't tell you

- **Travel times are modelled, not measured.** They come from land cover, roads and slope, not from people's real journeys.
- **The facility list is from around 2019 and covers public facilities only.** Newer health centres, private clinics and
  most health posts are missing. That is why the OpenStreetMap range is reported. Facilities across the border are not
  counted, so border areas may look worse than they are.
- **Distance is not the only barrier.** Cost, opening hours, staffing, quality and trust all matter and are not modelled.
- **District comparisons are averages.** They can hide differences within a district, and 30 districts is a small sample.
  The density link is a lead, not a cause.
- **Placement sites are areas to look at, not plots to build on.** Land, roads, staff, cost and capacity are ignored. Any
  real use would start by checking the current facility list.
- **Data years differ:** facilities around 2019, population 2020, poverty 2024.

## Reproduce it

Python 3.12. `pdftotext` (from poppler-utils) is needed to read the poverty table, and Node.js is only needed to test
the explorer's engine.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Notebooks download and cache every input in data/raw/ on first run, then work offline.
for n in 01 02 03 04; do python notebooks/build_$n.py; done   # (re)build the notebooks from their scripts
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
python -m src.export_web   # data files for the explorer in docs/
python -m src.make_gif     # figures/placement_animation.gif
pytest                     # 27 tests, including Python vs JavaScript agreement
```

To view the explorer locally: `python -m http.server --directory docs` and open http://localhost:8000.

| Notebook | What it does |
|---|---|
| [01_data](notebooks/01_data.ipynb) | Downloads and inspects facilities, friction, population and boundaries |
| [02_traveltime](notebooks/02_traveltime.ipynb) | Travel-time engine, validation against MAP, OpenStreetMap sensitivity, first numbers |
| [03_districts](notebooks/03_districts.ipynb) | Who is far from care by district; terrain, poverty, remoteness and density |
| [04_placement](notebooks/04_placement.ipynb) | Where new centres would help most, under two goals, vs random and farthest-first |

## Data and citations

- **Health facilities:** Maina J, Ouma PO, Macharia PM, et al. A spatial database of health facilities managed by the
  public health sector in sub Saharan Africa. *Scientific Data* 6, 134 (2019).
  [doi:10.1038/s41597-019-0142-2](https://doi.org/10.1038/s41597-019-0142-2). Via
  [HDX](https://data.humdata.org/dataset/health-facilities-in-sub-saharan-africa) (CC BY).
- **Travel friction and published travel-time maps:** Weiss DJ, et al. Global maps of travel time to healthcare
  facilities. *Nature Medicine* 26, 1835–1838 (2020). Malaria Atlas Project, CC BY 4.0.
- **Population:** WorldPop, Global High Resolution Population Denominators Project, 2020, 1 km UN-adjusted
  ([worldpop.org](https://www.worldpop.org/), CC BY 4.0).
- **Boundaries:** Runfola D, et al. geoBoundaries: A global database of political administrative boundaries.
  *PLoS ONE* 15(4): e0231866 (2020). CC BY 4.0.
- **Elevation:** Copernicus DEM GLO-90, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided
  under COPERNICUS by the European Union and ESA.
- **Poverty:** National Institute of Statistics of Rwanda. EICV7 Poverty Profile (2025), Annex B: district poverty rates.
- **OpenStreetMap health facilities:** © OpenStreetMap contributors (ODbL), via the
  [Humanitarian OpenStreetMap Team export](https://data.humdata.org/dataset/hotosm_rwa_health_facilities).
- **2-hour benchmark:** Meara JG, Leather AJM, Hagander L, et al. Global Surgery 2030: evidence and solutions for
  achieving health, welfare, and economic development. *The Lancet* 386(9993): 569–624 (2015).
- **Greedy placement guarantee:** Nemhauser GL, Wolsey LA, Fisher ML. An analysis of approximations for maximizing
  submodular set functions—I. *Mathematical Programming* 14, 265–294 (1978).

## Licence

The code is released under the [MIT License](LICENSE). The data keep their own licences, listed above (most are Creative Commons
Attribution, CC BY; OpenStreetMap data is ODbL): credit the original sources if you reuse them.

---

Built by Ayomide Adeleye as a health-data portfolio project. Companion to
[a study of climate and malaria in Rwanda](https://github.com/Aadeleye11/Climate-and-malaria-across-African-regions).
