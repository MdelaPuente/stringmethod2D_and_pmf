# Author: Miguel de la Puente
# based on the original implementation of Akash Pallath
# Licensed under the MIT License, see LICENSE for details
# 
# see: 
# - String method for the study of rare events, W. E, W. Ren, E. Vanden-Eijnden, Phys. Rev. B, 66, 052301, 2002
# - Chapter 8, M. Tuckerman, Statistical Mechanics: Theory and Molecular Simulation, OUP Oxford, 2010   

import numpy as np
import matplotlib as mpl
mpl.rcParams['axes.linewidth'] = 2
mpl.rcParams['mathtext.fontset'] = 'cm'   
mpl.rcParams['font.family'] = 'sans-serif'
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.interpolate import interp1d, splprep, splev, LinearNDInterpolator, RectBivariateSpline
from scipy.integrate import simpson


class freestring2D:
    """
    Class containing methods to compute the minimum (free) energy path between two
    points on an energy landscape $V$ and to perform orthogonal integration along the
    MFEP to obtain a potential of mean force.
    It can handle periodic surfaces as well as fixed, free, and semi-free string endpoints.

    Args:
        x: Array of shape (nx,) specifying x-axis coordinates of grid.
        y: Array of shape (ny,) specifying y-axis coordinates of grid.
        V: Array of shape (ny, nx) or (nx, ny) specifying (free) energy values at each point on the grid.
            Missing values should be set to np.inf.
        indexing: Indexing of V array ('xy' specifies (ny, nx), 'ij' specifies (nx, ny); default = 'xy').
        x_periodic: Bool, whether the surface is periodic along x ; default = False
        y_periodic: Bool, whether the surface is periodic along y ; default = False
        x_period: Float, periodicity along x ; default = None
        y_period: Float, periodicity along y ; default = None

    Attributes:
        x: Array of shape (nx,) or (3*nx,) if periodic, specifying x-axis coordinates of grid.
        x_periodic: Bool, whether the surface is periodic along x
        y: Array of shape (ny,) or (3*ny,) if periodic, specifying y-axis coordinates of grid.
        y_periodic: Bool, whether the surface is periodic along y
        V: Array of shape (ny, nx) or (nx, ny) (adapted according to periodicity) specifying 
           (free) energy values at each point on the grid.
        X: Grid of shape (ny, nx) or (nx, ny) (adapted according to periodicity) containing 
           x-coordinates of each point on the grid.
        Y: Grid of shape (ny, nx) or (nx, ny) (adapted according to periodicity) containing 
           y-coordinates of each point on the grid.
        indexing: Indexing of V, X, and Y arrays ('xy' specifies (ny, nx), 'ij' specifies (nx, ny); default = 'xy').
        gradX: Gradient in x.
        gradY: Gradient in y.
        x_period: periodicity along x (default=None)
        y_period: periodicity along y (default=None)
        interp_grad_x: linear interpolation of the gradient in x
        interp_grad_y: linear interpolation of the gradient in y
        interp_V: B-spline interpolation of the surface
        string_traj: Trajectory showing the evolution of the string (default=[]).
        mep: Converged minimum energy path (default=None, if not converged).
        mep_fine: Spline interpolation of the mep used for pmf (default=None)
        pmf: Integrated potential of mean force along mep (default=None)
    """

    DEFAULT_PLOT_OPTIONS = {
        "clip_min": None,
        "clip_max": None,
        "lvs": None,
        "cmap": "Spectral_r",
        "figsize": (12, 8),
        "xname": "",
        "yname": "",
        "title": "",
        "cblabel": "Free energy [kcal/mol]",
        "xlims": None,
        "ylims": None,
        "ticks_vals": [],
        "ticks_syms": [],
        "markersize":100
    }

    
    def __init__(self, x, y, V, indexing="xy", 
                 x_periodic=False,
                 y_periodic=False,
                 x_period=None,
                 y_period=None
                ):
        # periodicity
        self.x_periodic = x_periodic
        self.y_periodic = y_periodic
        
        if self.x_periodic:
            if x_period is None:
                raise ValueError(
                    "x_period must be provided when x_periodic=True"
                )

            if not isinstance(x_period, (int, float)):
                raise TypeError(
                    "x_period must be a float or int"
                )

            self.x_period = float(x_period)

            # Tile x dimension:
            x = np.concatenate([x - self.x_period, x, x + self.x_period])
            V = np.tile(V, (3,1))
        else:
            self.x_period = None

        
        if self.y_periodic:
            if y_period is None:
                raise ValueError(
                    "y_period must be provided when y_periodic=True"
                )

            if not isinstance(y_period, (int, float)):
                raise TypeError(
                    "y_period must be a float or int"
                )

            self.y_period = float(y_period)

            # Tile y dimension:
            y = np.concatenate([y - self.y_period, y, y + self.y_period])
            V = np.tile(V, (1,3))

        else:
            self.y_period = None
        
        
        self.x = x
        self.y = y
        self.V = V

        # Generate grids
        self.X, self.Y = np.meshgrid(x, y, indexing=indexing)
        self.grid = np.vstack([self.X.ravel(), self.Y.ravel()]).T

        # Compute gradients
        self.indexing = indexing

        if self.indexing == "xy":
            self.gradY, self.gradX = np.gradient(self.V, self.x, self.y)
        elif self.indexing == "ij":
            self.gradX, self.gradY = np.gradient(self.V, self.x, self.y)
        else:
            raise ValueError("Indexing method not recognized.")

        # Interpolate the gradients and surface once and for all:
        self.interp_grad_x = LinearNDInterpolator(self.grid, self.gradX.ravel())
        self.interp_grad_y = LinearNDInterpolator(self.grid, self.gradY.ravel())
        if self.indexing == "xy":
            # Transpose V since RectBivariateSpline expects (nx,ny) format!
            self.interp_V = RectBivariateSpline( self.x, self.y, self.V.T )
        elif self.indexing == "ij":
            self.interp_V = RectBivariateSpline( self.x, self.y, self.V )
        else:
            raise ValueError("Indexing method not recognized.")
            
        
        # String method variables and PMF
        self.string_traj = []
        self.mep = None
        self.mep_fine = None
        self.pmf = None

    
    def compute_mep(
        self,
        begin,
        end,
        mid=[],
        spline_order=2,
        npts=100,
        integrator="forward_euler",
        dt=0.1,
        tol=None,
        maxsteps=100,
        traj_every=10,
        flexible=True,
        semiflexible_start=False,
        semiflexible_end=False
    ):
        """
        Computes the minimum (free) energy path. The points `begin`
        and `end` and the midpoints passed through `mid` are used to generate
        an initial guess (a k-order spline which interpolates through all the points).
        If no midpoints are defined, then the initial guess is a line connecting `begin`
        and `end`. If `flexible` is set to False, the ends of the string are fixed to `begin`
        and `end`, otherwise the ends of the string are free to move. "semiflexible" options
        allow to fix only one endpoint.

        Args:
            begin: Array of shape (2,) specifying starting point of the string.
            end: Array of shape (2,) specifying end point of the string.
            mid: List of arrays of shape (2,) specifying points between `begin` and `end`
                to use for generating an initial guess of the minimum energy path (default=[]).
            spline_order: Order of spline interpolating begin, mid, and end (default=2).
            npts: Number of points between any two valuesalong the string (default=100).
            integrator: Integration scheme to use (default='forward_euler'). Options=['forward_euler'].
            dt: Integration timestep (default=0.1).
            tol: Convergence criterion; stop stepping if string has an RMSD < tol between
                consecutive steps (default = max{npts^-4, 10^-10}).
            maxsteps: Maximum number of steps to take (default=100).
            traj_every: Interval to store string trajectory (default=10).
            flexible: If False, the ends of the string are fixed (default=True).
            semiflexible_start: If True, it overrides flexible, optimize only starting point of string, but not end
            semiflexible_end: If True, it overrides flexible, optimize only ending point of string, but not start

        Returns:
            mep: Array of shape (npts, 2) specifying string images along the minimum energy path between `begin` and `end`.
        """
        # Calculate params
        if tol is None:
            tol = max([npts**-4, 1e-10])

        # Both semiflexibles = flexible (duh)
        if semiflexible_start and semiflexible_end:
            flexible = True

        # Generate initial guess
        if len(mid) > 0:
            points = np.array([begin, *mid, end])  # shape (N, 2)
            
            # Parameterize points (automatic chord-length parameterization)
            tck, u = splprep(points.T, k=spline_order, s=0)

            # Sample the spline
            u_fine = np.linspace(0, 1, npts)
            string_x, string_y = splev(u_fine, tck)

        else:
            string_x = np.linspace(begin[0], end[0], npts)
            string_y = np.linspace(begin[1], end[1], npts)

        string = np.vstack([string_x, string_y]).T

        # Store initial guess
        self.string_traj = []
        self.string_traj.append(string)

        # Loop
        old_string = np.zeros_like(string)

        for tstep in range(1, maxsteps + 1):
            # Integrator step
            if integrator == "forward_euler":
                old_string[:] = string
                string = self.step_euler(string, dt, flexible=flexible, semiflexible_start=semiflexible_start, semiflexible_end=semiflexible_end)
            else:
                raise ValueError("Invalid integrator")

            # Reparameterize string (equal arc length reparameterization)
            arclength = np.hstack([0, np.cumsum(np.linalg.norm(string[1:] - string[:-1], axis=1))])
            arclength /= arclength[-1]
            reparam_x = interp1d(arclength, string[:, 0])
            reparam_y = interp1d(arclength, string[:, 1])
            gamma = np.linspace(0, 1, npts)
            string = np.vstack([reparam_x(gamma), reparam_y(gamma)]).T

            # Store
            if tstep % traj_every == 0:
                self.string_traj.append(string)
                # Print convergence
                print(
                    "Change in string: {:.10f}".format(
                        np.sqrt(np.mean((string - old_string) ** 2))
                    )
                )

            # Test for convergence
            if np.sqrt(np.mean((string - old_string) ** 2)) < tol:
                break

        # Store minimum energy path
        self.mep = string


    def step_euler(self, string, dt, flexible=True, semiflexible_start=False, semiflexible_end=False):
        """
        Evolves string images in time in response to forces calculated from the energy landscape.
        Since these are determined by the original potential, we use a LinearNDInterpolator defined
        upon initialization. 

        Args:
            string: Array of shape (npts, 2) specifying string images at the previous timestep.
            dt: Timestep.
            flexible: If False, the ends of the string are fixed (default=True).
            semiflexible_start: If True, it overrides flexible, optimize only starting point of string, but not end
            semiflexible_end: If True, it overrides flexible, optimize only ending point of string, but not start

        Returns:
            newstring: Array of shape (npts, 2) specifying string images after a timestep.
        """
        # Compute gradients at string points using the original interpolation
        string_grad_x = self.interp_grad_x(string)
        string_grad_y = self.interp_grad_y(string)

        grads = np.vstack([string_grad_x, string_grad_y]).T

        # handle possible NaNs (outside convex hull)
        mask = np.isnan(grads)
        grads[mask] = 0.0
    
        h = np.max(np.linalg.norm(grads, axis=1))

        # Euler step
        if semiflexible_start and not semiflexible_end:
            string[:-1] = (
                string[:-1] - dt * np.vstack([string_grad_x, string_grad_y]).T[:-1] / h
            )
        elif not semiflexible_start and semiflexible_end:
            string[1:] = (
                string[1:] - dt * np.vstack([string_grad_x, string_grad_y]).T[1:] / h
            )
        elif flexible:
            string = string - dt * np.vstack([string_grad_x, string_grad_y]).T / h
        else:
            string[1:-1] = (
                string[1:-1] - dt * np.vstack([string_grad_x, string_grad_y]).T[1:-1] / h
            )

        return string


    def get_mep_energy_profile(self):
        energy_mep = self.interp_V.ev( self.mep[:,0], self.mep[:,1])
        return self.mep, energy_mep

        

    def get_mep_pmf(self, 
                    Gamma, 
                    dg,
                    kT=0.596,
                    mep_smoothing=9e-2, 
                    mep_spline_order=3):
        
        """
        Computes the potential of mean force along a converged mep by computing the partition
        function explicitly along the orthogonal direction to the mep. The function smooths the
        mep to prevent "kinks" coming from sharp changes in the mep (ie. the actual coordinate
        used for the PMF is not the "real" mep but should be close enough)

        Args:
            Gamma: length of the integration segment of the potential along the orthogonal
                   coordinate. For large enough values the PMF should not depend on gamma (this depends
                   on kT and the stiffness of the potential --> check independence)
            dg: integration step along the orthogonal coordinate (choose small enough so that PMF is also
                independent of this parameter)
            kT: thermal energy in same units as self.V ; default kT=0.596
            mep_smoothing: smoothing of the mep B-spline (larger = more smoothing, see scipy.interpolate.splprep)
            mep_spline_order: degree of the mep B-spline (don't use even number with small smoothing, see see scipy.interpolate.splprep)

        Returns:
            mep_fine: B-spline of the mep evaluated on 20*number of points in mep (very fine path)
            pmf: Array of shape (npts) specifying PMF values along the minimum energy path.
        """
        
        # Requires a converged mep first:
        if self.mep is None:
            print("PMF cannot be computed before obtaining a converged MFEP!")
            return None
        
        # Fit a spline on the mep and define a finer, smooth path:
        tck, u = splprep( self.mep.T, s = mep_smoothing, k = mep_spline_order)
        u_fine = np.linspace( 0, 1, 20*len(u))

        # New, smooth path and tangent directions:
        x,y    = splev( u_fine, tck )
        vecs_rs = np.vstack( [x,y] ).T
        N_nodes = vecs_rs.shape[0]

        # V along the finer path nodes:
        MFE_fine = np.array( [ self.interp_V.ev( point[0], point[1] ) for point in vecs_rs] )
        self.mep_fine = vecs_rs

        # Path vectors:
        dx, dy = splev( u_fine, tck, der=1 )
        vecs_s = np.vstack([dx,dy]).T
        vecs_s /= np.linalg.norm( vecs_s, axis=1)[:, None]

        # Orthogonal vectors (rotate by 90°)
        vecs_z = np.column_stack([-vecs_s[:,1], vecs_s[:,0]])

        # number of points in the positive segment for orthogonal integration
        n_perp = int(Gamma/dg)-1 

        # Orthogonal grid for every node in the mep:
        # F/V along this grid for every node
        F_grid = np.zeros( (N_nodes, 2*n_perp) )
        # Integrated pmf along the mep
        PMF = np.zeros( N_nodes )

        # Build orthogonal partition function at each node
        for inode in range(N_nodes):
            # fill the F_grid for this node
            for i,gamma in enumerate(np.linspace(-Gamma, Gamma, 2*n_perp)):
                point = vecs_rs[inode] + gamma * vecs_z[inode]
                F_grid[inode, i] = self.interp_V.ev( point[0], point[1] )
            # Compute the PMF as:
            # PMF[node] = -kT * log( Z_perp[node] )
            PMF[inode] = -kT*np.log( simpson( np.exp( - F_grid[inode]/kT ), np.linspace(-Gamma, Gamma, 2*n_perp) ))
        # Store pmf
        self.pmf = PMF

    

    def plot_V(self, **kwargs):
        """
        Generates a filled contour plot of the energy landscape $V$.

        Args are given by modifyng the DEFAULT_PLOT_OPTIONS:
            clip_min: float, set the minimal value of V
            clip_max: float, set the maximal value of V
            cmap: Colormap for plot.
            levels: Levels to plot contours at (see matplotlib contour/contourf docs for details).
            figsize: figure size. default=(12,8)
            xname: set name of x variable, default=\"\"
            yname: set name of y variable, default=\"\"
            title: set a name for the plot, default=\"\"
            cblabel: set a name for the colorbar, default=\"Free energy [kcal/mol]\"
            xlims: set limits along x, default = []
            ylims: set limits along y, default = []
            ticks_vals: set custom tick values, default=[]
            ticks_syms: set the symbols for the ticks, default=[]
        """
        opts = {**self.DEFAULT_PLOT_OPTIONS, **kwargs}
        
        fig, ax = plt.subplots(figsize=opts["figsize"])

        V = self.V
        if opts["clip_min"] is not None:
            V = V.clip(min=opts["clip_min"])
        if opts["clip_max"] is not None:
            V = V.clip(max=opts["clip_max"])


        p = ax.contourf(self.X, self.Y, V, levels=opts["lvs"], shading='auto', cmap=opts["cmap"])
        ax.contour(self.X, self.Y, V, levels=opts["lvs"], colors='k', linewidths=1, linestyles="-", alpha=0.5)
        cbar = plt.colorbar(p)
        cbar.set_label(opts["cblabel"], size=20)
        cbar.ax.tick_params(labelsize=22)
        
        ax.set_xlabel(opts["xname"], size=22)
        ax.set_ylabel(opts["yname"], size=22)
        if opts["xlims"] != []:
            ax.set_xlim(opts["xlims"])
        if opts["ylims"] != []:
            ax.set_ylim(opts["ylims"])
        
        ax.set_title(opts["title"], size=22)
        ax.tick_params(axis='both', labelsize=20)
        if opts["ticks_vals"] != []:
            if len(opts["ticks_vals"]) == len(opts["ticks_syms"]):
                ax.set_xticks( opts["ticks_vals"], opts["ticks_syms"], fontsize=20 )
                ax.set_yticks( opts["ticks_vals"], opts["ticks_syms"], fontsize=20 )
            else:
                raise ValueError( "Must provide same amount of tick values and symbols")

        return fig, ax, cbar

    def plot_mep(self, **kwargs):
        """
        Plots the minimum energy path on the energy landscape $V$.

        Args:
            **plot_V_kwargs: Keyword arguments for plotting the energy landscape V.
        """
        opts = {**self.DEFAULT_PLOT_OPTIONS, **kwargs}
        fig, ax, cbar = self.plot_V(**kwargs)
        ax.scatter(self.mep[0, 0], self.mep[0, 1], edgecolor='k',s=opts["markersize"] ,linewidths=2)
        ax.scatter(self.mep[-1, 0], self.mep[-1, 1], edgecolor='k',s=opts["markersize"], linewidths=2)
        ax.plot(self.mep[:, 0], self.mep[:, 1], c='k', lw=2)
        if self.mep_fine is not None:
            ax.plot(self.mep[:, 0], self.mep[:, 1], c='white', ls="--", lw=1) # should overlap the other!
        return fig, ax, cbar

    def plot_mep_energy_profile(self, figsize=(12,8), yname="Free energy [kcal/mol]"):
        """
        Plots the energy profile along the minimum energy path in $V$.
        """
        energy_mep = self.interp_V.ev( self.mep[:,0], self.mep[:,1])
        E0 = np.min(energy_mep)
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(np.linspace(0, 1, len(energy_mep)), energy_mep-E0)
        ax.tick_params(axis='both', labelsize=20)
        ax.set_ylabel(yname, size=22)
        ax.set_xlabel("Path progression $s$", size=22)
        
        return fig, ax

    def plot_pmf_mep_comparison(self, figsize=(12,8), yname="Free energy [kcal/mol]"):
        """
        Compare the PMF and MFEP
        """
        if self.pmf is None:
            print("Compute the pmf first with get_mep_pmf(), then plot it with this function!")
            return None
        
        energy_mep = self.interp_V.ev( self.mep[:,0], self.mep[:,1])
        E0 = np.min(energy_mep)
        W = self.pmf
        W0 = np.min(W)
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(np.linspace(0, 1, len(energy_mep)), energy_mep-E0, label="MEP")
        ax.plot(np.linspace(0, 1, len(self.pmf)), self.pmf-W0, label="PMF")
        ax.tick_params(axis='both', labelsize=20)
        ax.set_ylabel(yname, size=22)
        ax.set_xlabel("Path progression $s$", size=22)
        ax.legend(prop={"size":22})
        return fig, ax

    def plot_string_evolution(self, string_cmap=cm.gray, **plot_V_kwargs):
        """
        Plots the evolution of the string on the energy landscape $V$.

        Args:
            string_cmap: Colormap to use for plotting the evolution of the string.
            **plot_V_kwargs: Keyword arguments for plotting the energy landscape V.
        """
        fig, ax, cbar = self.plot_V(**plot_V_kwargs)
        colors = string_cmap(np.linspace(0, 1, len(self.string_traj)))
        for sidx, string in enumerate(self.string_traj):
            ax.plot(string[:, 0], string[:, 1], "--", color=colors[sidx])

        return fig, ax, cbar
