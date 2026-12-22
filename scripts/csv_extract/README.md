## Extract Vector from CSVFile

### Usage
```bash
$ python3 csv_extract.py --base-csv /path/to/base.csv \
	--base-id-name id --base-vector-name feature \
	--query-csv /path/to/query.csv \
	--query-id-name id --query-vector-name feature \
	--output /path/to/output.h5 --overwrite
```

For the expected HDF5 dataset layout used by `eval_performance` and `autotune`, see
[`docs/docs/en/src/tuning/autotune_and_eval.md`](../../docs/docs/en/src/tuning/autotune_and_eval.md#hdf5-dataset-format)
(<https://vsag.io/docs/en/tuning/autotune_and_eval.html#hdf5-dataset-format>).
