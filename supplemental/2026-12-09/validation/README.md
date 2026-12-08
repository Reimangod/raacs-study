# Validation and simulation archive

The [catalog](catalog.json) indexes the archived studies by experiment family.
It includes QRE workflow, finite sampling, and classical candidate controls;
ADAPT paper-input reproductions and matched-resource controls; H12 candidate
and fixed-dimension experiments; seed, spin, and candidate-source ablations;
and larger active-space controls. Individual trials, diagnostics, intermediate
recorded scores, construction traces, and incomplete numerical runs are
retained when available. A study family can contain multiple geometry, seed,
or parameter settings.

- [Tables and experimental notes](tables/)
- [Study-wide summaries and protocols](overview/)
- [Numerical source snapshots](source/)
- [Compressed numerical records by study family](data/)

The JSON Lines archives are gzip files. Each line has the original relative
path and a `data` value, or a `jsonl` array for a formerly streamed file.
An original non-finite JSON constant is represented by `null`. Larger
families have numbered parts. For example, `gzip -dc` can read a part into a
local JSON tool. The archived paths identify the acquisition artifacts.

The validation archive retains numerical records, CSVs, and experiment-specific
scripts. Transient process logs, databases, software environments, duplicate
copy directories, generated figures, bulky intermediate state arrays, and
third-party downloads are omitted. Code here records the analysis as conducted.
Some scripts refer to local checkout placeholders and to optional packages or
inputs. The hardware supplement separately includes raw readouts and QPY
circuits, and the H12 CPU case includes its numerical replay inputs.
