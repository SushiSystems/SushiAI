# modules/vision/imaging/include/SushiAI/vision/imaging: partner_source.hpp, dataset_partners.hpp


## PartnerSource

The seam with one job: `choose(index, random)` returns the three partner indices of one sample
from exactly three draws. `draw_mosaic` calls it once per sample, before the gate, so a source
that keeps state sees every sample of an open epoch. A training pipeline owns its source
through a `std::unique_ptr`.

## DatasetPartners

The reference's rule under a RAM cache (`data/augment.py:501-502`): three times
`random.index(dataset size)`. It keeps no state.
