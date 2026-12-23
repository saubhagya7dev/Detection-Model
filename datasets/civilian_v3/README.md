# Outdoor training supplement

The manifest references 1,361 existing outdoor training images in `../aerial_v1_Dataset/images/test/img` and their VOC XML files in the adjacent `xml` directory. The historical folder name is misleading. The project already used this collection for training. It is excluded from benchmark counts.

Run `.venv/bin/python -m aerial.experiments.prepare` from the repository root to rebuild the sorted manifest. Each row stores a filename and SHA-256 hashes for both files. Source pixels and boxes stay unchanged. A visual spot check found buildings, trees, fields and sky across the collection.

Of 2,200 source files, 539 repeated image bytes and 300 fell outside the single-object size selection. The script also checks against V2 and hobby aircraft image hashes, verifies image dimensions, and rejects tiny or near-uniform box interiors. This screening cannot establish identity, complete labeling or independence of near-duplicate scenes. It does not confer redistribution rights. Review source terms before sharing data.

The main training set also uses the reviewed V2 and civilian fixed-wing training splits described in their respective folders. Evaluation data stays separate. See [the release report](../../docs/V3.md).
