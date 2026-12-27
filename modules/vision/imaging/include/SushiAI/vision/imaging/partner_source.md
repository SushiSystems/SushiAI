# modules/vision/imaging/include/SushiAI/vision/imaging: partner_source.hpp, dataset_partners.hpp


## PartnerSource

The seam with one job: `choose(index, random)` returns the three partner indices of one sample
from exactly three draws. `draw_mosaic` calls it once per mosaic, after the gate has opened, so a
source that keeps state sees the samples that become a mosaic. A training pipeline owns its source
through a `std::unique_ptr`.

## DatasetPartners

Three times `random.index(dataset size)`, so each partner is any image of the dataset with equal
chance. It keeps no state.
