| 1 | Dense (bge-small) | 0.512 | 0.744 | 0.907 | 0.664 | baseline |
| 2 | BM25 | 0.372 | 0.628 | 0.674 | 0.519 | worse than dense |
| 3 | Hybrid (dense+BM25, RRF) | 0.395 | 0.721 | 0.860 | 0.575 | worse than dense |
| 4 | Dense + cross-encoder rerank (top-30) | 0.721 | 1.000 | 1.000 | 0.853 | best |
| 5 | Hybrid + rerank | 0.721 | 1.000 | 1.000 | 0.853 | same as 4 |