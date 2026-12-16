# Inputs

Download [MovieLens 25M](https://grouplens.org/datasets/movielens/25m/) from GroupLens. Use the [November 2019 release](https://files.grouplens.org/datasets/movielens/ml-25m.zip), not the rolling latest collection. Keep the archive outside this repository. From the package root, run `python inputs.py /path/to/ml-25m.zip` or pass the directory containing the extracted CSVs. Preserve the original line endings. The importer verifies SHA-256 hashes before installing files. Check an existing installation with `python inputs.py`.

| File | Use |
| --- | --- |
| genome-tags.csv | Tag IDs, names and column order |
| genome-scores.csv | Movie ID × tag relevance |
| movies.csv | IDs and titles, including years |
| ratings.csv | User, movie, rating and title popularity |
| links.csv | IMDb and TMDb lookups |

The reference hashes in sha256.json identify the files used by the analysis. There is no need to import tags.csv. Source files and generated catalogs stay local. Do not commit them, user uploads, or generated examples.

Follow the [MovieLens 25M usage license](https://files.grouplens.org/datasets/movielens/ml-25m-README.html). GroupLens requires acknowledgment, prohibits implied endorsement, and requires separate permission to redistribute the dataset or use it commercially. This package includes analysis code, author-supplied labels and fitted population parameters. It grants no rights to the underlying data.

- F. Maxwell Harper and Joseph A. Konstan (2015). [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872).
- Jesse Vig, Shilad Sen and John Riedl (2012). [The Tag Genome: Encoding Community Knowledge to Support Novel Interaction](https://doi.org/10.1145/2362394.2362395).
