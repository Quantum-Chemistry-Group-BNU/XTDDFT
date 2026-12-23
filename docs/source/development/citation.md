# How to Cite

When using **XTDDFT** in academic publications, please cite the foundational papers for spin-adapted open-shell TD-DFT, spin-adapted spin-flip-down TD-DFT, and spin-orbit coupling state interaction:

## Spin-Adapted Open-Shell TD-DFT (X-TDDFT / XTDA)

- **Li & Liu (2010)**: Z. Li and W. Liu, *Spin-adapted open-shell random phase approximation and time-dependent density functional theory. I. Theory*, J. Chem. Phys. **133**, 064106 (2010).

```bibtex
@article{li2010spin,
  title={Spin-adapted open-shell random phase approximation and time-dependent density functional theory. I. Theory},
  author={Li, Zhendong and Liu, Wenjian},
  journal={The Journal of Chemical Physics},
  volume={133},
  number={6},
  pages={064106},
  year={2010},
  publisher={AIP Publishing}
}
```

## Spin-Adapted Spin-Flip-Down TD-DFT (XSF-TDA-down)

- **Zhao & Li (2026)**: H. Zhao and Z. Li, *Spin-adapted open-shell time-dependent density functional theory: towards a simple and accurate method for spin-flip-down excitations*, Molecular Physics, e2631735 (2026).

```bibtex
@article{zhao2026spin,
  title={Spin-adapted open-shell time-dependent density functional theory: towards a simple and accurate method for spin-flip-down excitations},
  author={Zhao, Hewang and Li, Zhendong},
  journal={Molecular Physics},
  pages={e2631735},
  year={2026},
  publisher={Taylor \& Francis}
}
```

## Combining Spin-Adapted Open-Shell TD-DFT with Spin-Orbit Coupling (SOC-SI)

- **Li, Suo, Zhang, Xiao & Liu (2013)**: Z. Li, B. Suo, Y. Zhang, Y. Xiao, and W. Liu, *Combining spin-adapted open-shell TD-DFT with spin--orbit coupling*, Molecular Physics **111**(24), 3741–3755 (2013).

```bibtex
@article{li2013combining,
  title={Combining spin-adapted open-shell TD-DFT with spin--orbit coupling},
  author={Li, Zhendong and Suo, Bingbing and Zhang, Yong and Xiao, Yunlong and Liu, Wenjian},
  journal={Molecular Physics},
  volume={111},
  number={24},
  pages={3741--3755},
  year={2013},
  publisher={Taylor \& Francis}
}
```

## MECI Optimization Algorithms Implemented in `MECI`

The two-stage single-ended MECI optimizer (`XTDDFT.XTDDFT.optimize.MECI`) combines the following conical-intersection optimization algorithms:

- **Bearpark, Robb & Schlegel (1994)**: M. J. Bearpark, M. A. Robb, and H. B. Schlegel, *A direct method for the location of the lowest energy point on a potential surface crossing*, Chem. Phys. Lett. **223**, 269–274 (1994).
- **Levine, Coe & Martínez (2008)**: B. G. Levine, J. D. Coe, and T. J. Martínez, *Optimizing conical intersections without derivative coupling vectors: Application to multistate multireference second-order perturbation theory (MS-CASPT2)*, J. Phys. Chem. B **112**, 405–413 (2008).
- **Sicilia, Blancafort, Bearpark & Robb (2008)**: F. Sicilia, L. Blancafort, M. J. Bearpark, and M. A. Robb, *New algorithms for optimizing and linking conical intersection points*, J. Chem. Theory Comput. **4**, 257–266 (2008).
- **Maeda, Ohno & Morokuma (2010)**: S. Maeda, K. Ohno, and K. Morokuma, *Updated branching plane for finding conical intersections without derivative coupling vectors*, J. Chem. Theory Comput. **6**, 1538–1545 (2010).

## License

XTDDFT is released under the **Apache License 2.0**.
