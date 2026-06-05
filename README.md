# stringmethod2D_and_pmf

Python implementation of the [string method](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.66.052301) to find minimum (free) energy paths on 2D surfaces. This implementation is largely based on the open source implementation of Akash Pallath, publicly available in [Github](https://github.com/apallath/stringmethod/tree/main). An original method for computing the Potential of Mean Force (PMF) along the MEP was added to the main class String2D. Beyond this new functionality, some changes were performed to the original implementation (detailed below).

## Installation

The module should work with any modern installation of python (was tested with python 3.10). The only libraries required are: `numpy`, `scipy` and `matplotlib`. They can be installed to the active conda environment with
```
conda install numpy scipy matplotlib
```
The module can then be installed with
```
pip install -e .
```
Remove the `-e` option if you do not plan to modify the module.

## Calculation of the PMF:

A 2D free energy surface (FES) measures the joint probability of the $`x`$ and $`y`$ coordinates simultaneously:

$$F( x, y ) = -k_BT \ln \mathbb{P}(x, y)$$

A given process from point $`R`$ to point $`P`$ on this surface (ex: reaction mechanism) can then be described by the minimum free energy path (mfep):

```math
{\xi} :
\begin{array}{rcl}
[0,1] & \to & \mathbb{R}^2 \\
s & \mapsto & \begin{pmatrix} x(s) \\ y(s) \end{pmatrix}
\end{array}
```

defined such that:

$$
{\xi}(0) \equiv \text{R},~{\xi}(1) \equiv \text{P, and} \hspace{0.5cm} \forall s\in[0,1] \hspace{0.5cm} {\xi}(s) \parallel {\nabla}F(x(s),y(s))
$$

and computed with the string method on a grid: 

$$
\{s_i\}\in [0,1] \to \begin{pmatrix} x(s_i) \\ y(s_i) \end{pmatrix} 
$$

The PMF of a point along the mfep is then defined as:

$$ 
W( s_i ) = -k_B T \ln \mathbb{P}(s_i) 
$$

Where here $s_i$ denotes the progression along the path, *ie*. the ensemble of $`{z}_j`$ points along the line orthogonal to the mfep at point ${\xi}(s_i)$:

$$ 
\{{z}_j\}=(x_{j},y_{j})\in \mathbb{R}^2 \/ \left( {z}_j - {\xi}(s_i) \right) \cdot \left( {\xi}(s_{i+1}) - {\xi}(s_i) \right) = 0 
$$

The PMF can then be estimated from the partition function obtained with the FES along this orthogonal line to the path:

$$ 
W( s_i ) = -k_B T \ln \left( \int d{z}~ e^{-\beta F( {z}(s_i) ) } \right) 
$$

In this implementation, the orthogonal vectors are simply obtained by applying a 90° rotation to the path vectors (unitary vectors between neighboring path nodes), the orthogonal line to the mfep in a given node is then the ensemble of points obtained along this vector up to an integration "thickness" $\Gamma$ (used to prevent mixing of different paths in complex cases, see `examples/2_real_case_application`).

## Usage

See the Jupyter notebooks in the `examples/` directory

## New functionalities to the string method implementation:
- periodic (free) energy surfaces are handled by tiling of the unitary surface (can be periodic along x, y, or both)
- gradient linear interpolators are (x & y) fitted on the full surface upon initialization and are then called by the propagator for the current string, this greatly increases execution speed compared to fitting the gradient surfaces on the string at every propagation step.
- surface interpolations are performed with `LinearNDInterpolator()` or `RectBivariateSpline().ev()` of `scipy.interpolate` instead of the older `griddata`
- the `UnivariateSpline()` function for path interpolation is replaced by the `splprep()` and `splev()` functions of `scipy.interpolate`
- the option to fix only the first/last node of the string was added to the `compute_mep()` method
- cosmetic changes were performed on the functions for plotting

## Sources
- String method theory: [W. E, W. Ren, E. Vanden-Eijnden, Phys. Rev. B 66, 052301, 2002](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.66.052301)
- [Implementation of Akash Pallath](https://github.com/apallath/stringmethod/tree/main)
- For theory on PMF see Chapter 8, M. Tuckerman, Statistical Mechanics: Theory and Molecular Simulation, 2nd edition, OUP Oxford, 2010

## License
Code provided under MIT License

