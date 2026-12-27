# Characterization tests

These tests record what NLQK does today, right or wrong, so that a later change to its
behaviour is noticed. They do not change the library.

    pip install hypothesis          # optional; property tests are skipped without it
    pytest tests/characterization

- Most tests pin current behaviour. A failure means behaviour changed.
- `@pytest.mark.quirk("Qn")` marks pinned behaviour that looks unintended (`pytest -m quirk`).
- `test_char_contract.py` holds what the docs promise but the code does not do. These are
  expected failures. When one starts passing, the run fails to remind you to remove its marker.

They use a fake server and a temporary home folder, and describe the NumPy backend. With CuPy
installed they are skipped unless `GITHUB_ACTIONS=true` is set.

## Things found

| Id | Where | What happens |
|---|---|---|
| Q1 | `cosine_similarity` | Already-normalized complex vectors are compared without the complex conjugate, so a vector does not score 1 with itself |
| Q2 | `is_normalized`, `check_states_equal` | A hidden relative tolerance of 1e-5 is added to the tolerance you ask for |
| Q3 | `cosine_similarity` | Real input returns a float if normalized, otherwise a complex number |
| Q4 | `pad_vector` | Keeps the input dtype; the docs say complex |
| Q5 | `pair_real_to_complex` | Pads odd lengths; the docs say it raises an error |
| Q6 | `pair_real_to_complex` | Accepts complex or 2-D input and mixes it silently |
| Q7 | `hamiltonian_to_state` | A matrix with 0 rows raises OverflowError; the docs say ValueError |
| Q8 | `hamiltonian_to_state` | Accepts non-Hermitian input and returns a state that is not normalized |
| Q9 | `normalize` | Values near 1e200 become all zeros; near 1e-200 it reports a zero vector |
| Q10 | `get_openai_embeddings` | The default model name is not in the list of valid names |
| Q11 | `get_openai_embeddings`, `get_embeddings` | Unfinished: always return an empty array |
| Q12 | `defaults` | text-embedding-ada-002 is listed with 1535 dimensions; it has 1536 |
| Q13 | `download_simlex999` | Any leftover zip, even a corrupt one, is reported as success |
| Q14 | packaging | Version is 0.0.3 in setup.py and 0.0.2 in pyproject.toml; CuPy is required even without a GPU |
| Q15 | `nlqk.embeddings` | Vector and state helpers are not re-exported |
| Q16 | backend choice | An installed but broken CuPy makes `import nlqk` fail |
