# Pre-reveal model decision record

The earlier four-feature models and their prediction files remain unchanged. No outcome labels or external course submission have been recorded. The post-audit implementation tested a six-feature alternative on training/validation only; its ranking was weaker, so it was not adopted.

The revision retains the original fitted models and changes only the operational cutoffs under a declared 10% training alert-budget scenario. Training OOF 90th percentiles are logistic 0.35941060145286735 and forest 0.33257731859668627. They were fixed in capacity_release/snapshot_lock.json before its separately preserved prediction run. Earlier blind scores already existed and are disclosed. This is a pre-reveal revision, not a pristine first blind lock.

The copied evaluator's receipt field threshold_changed=false means no threshold changed DURING that scoring run; it does not deny the earlier threshold revision documented in this record and lock. The new receipt is preserved exactly.

The budget is an implementation scenario, not an invented instructor requirement or documented human cost agreement. The improved alert precision on validation comes with much lower recall. Actual blind performance remains unknown without genuine outcomes. Do not use either original or revised score distributions to tune again after labels are revealed.

The report distinguishes this decision from full milestone completion. Historical timing, full extension-paper metric verification, actual label reveal and final defense are not checked complete by an artifact lock.
