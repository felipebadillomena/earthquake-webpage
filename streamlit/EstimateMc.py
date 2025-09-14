
import numpy as np
from scipy.stats import norm
from scipy.optimize import curve_fit
from scipy.special import gammaln
def fmd(mag, mbin):
    # Redondear cada magnitud al centro de su bin
    mi = np.arange(np.min(np.round(mag / mbin) * mbin),
                   np.max(np.round(mag / mbin) * mbin) + mbin,
                   mbin)
    
    nbm = len(mi)
    cumnbmag = np.zeros(nbm)

    # Conteo acumulado: número de eventos con mag > mi[i] - mbin/2
    for i in range(nbm):
        cumnbmag[i] = np.sum(mag > mi[i] - mbin / 2)

    # Conteo no acumulado: diferencia entre cumnbmag consecutivos
    cumnbmagtmp = np.append(cumnbmag, 0)
    nbmag = np.abs(np.diff(cumnbmagtmp))  # no acumulado

    return {
        'm': mi,          # Centros de bins
        'cum': cumnbmag,  # Frecuencia acumulada
        'noncum': nbmag   # Frecuencia no acumulada
    }

def maxc(mag, mbin):
    FMD = fmd(mag, mbin)  # FMD debe incluir también 'noncum'
    idx_max = np.argmax(FMD['noncum'])  # índice del valor máximo
    Mc = FMD['m'][idx_max]
    return {'Mc': Mc}


def gft(mag, mbin):
    FMD = fmd(mag, mbin)  # debe devolver un dict con 'm' y 'cum'
    McBound = maxc(mag, mbin)['Mc']
    Mco = McBound - 0.4 + (np.arange(15)) / 10
    R = np.zeros(15)

    for i in range(15):
        lower_bound = Mco[i] - mbin / 2
        indmag = np.where(mag > lower_bound)[0]

        if len(indmag) == 0:
            R[i] = 100
            continue

        b = np.log10(np.exp(1)) / (np.mean(mag[indmag]) - lower_bound)
        a = np.log10(len(indmag)) + b * Mco[i]
        FMDcum_model = 10 ** (a - b * FMD['m'])

        indmi = np.where(FMD['m'] >= Mco[i])[0]
        if np.sum(FMD['cum'][indmi]) == 0:
            R[i] = 100
            continue

        R[i] = np.sum(np.abs(FMD['cum'][indmi] - FMDcum_model[indmi])) / np.sum(FMD['cum'][indmi]) * 100

    indGFT = np.where(R <= 5)[0]
    if len(indGFT) != 0:
        Mc = Mco[indGFT[0]]
        best = "95%"
    else:
        indGFT = np.where(R <= 10)[0]
        if len(indGFT) != 0:
            Mc = Mco[indGFT[0]]
            best = "90%"
        else:
            Mc = McBound
            best = "MAXC"

    return {
        'Mc': Mc,
        'best': best,
        'Mco': Mco,
        'R': R
    }
 

def mbs(mag, mbin):
    McBound = maxc(mag, mbin)['Mc']
    Mco = McBound - 0.7 + np.arange(20) / 10  # 20 valores
    
    bi = np.zeros(20)
    unc = np.zeros(20)

    for i in range(20):
        lower_bound = Mco[i] - mbin / 2
        indmag = np.where(mag > lower_bound)[0]
        nbev = len(indmag)

        if nbev < 2:  # evitar división por cero en la varianza
            bi[i] = np.nan
            unc[i] = np.nan
            continue

        mag_mean = np.mean(mag[indmag])
        bi[i] = np.log10(np.exp(1)) / (mag_mean - lower_bound)

        # Shi & Bolt uncertainty
        variance = np.sum((mag[indmag] - mag_mean)**2)
        unc[i] = 2.3 * bi[i]**2 * np.sqrt(variance / (nbev * (nbev - 1)))

    # b-value moving average (ventana de 6 elementos)
    bave = np.array([np.nanmean(bi[i:i+6]) for i in range(15)])

    # Estabilidad por diferencia entre valores consecutivos
    dbi = np.abs(bave - bi[:15])
    indMBS = np.where(dbi <= unc[:15])[0]

    if len(indMBS) > 0:
        Mc = Mco[indMBS[0]]
    else:
        Mc = McBound  # fallback

    return {
        'Mc': Mc,
        'Mco': Mco,
        'bi': bi,
        'unc': unc,
        'bave': bave
    }


def emr(mag, mbin):
    FMD = fmd(mag, mbin)
    nbm = len(FMD['m'])
    McMAXC = maxc(mag, mbin)['Mc']
    
    mu = abs(McMAXC / 2)
    sig = abs(McMAXC / 4)
    if mu > 1:
        mu = abs(McMAXC / 10)
        sig = abs(McMAXC / 20)

    McBound = McMAXC
    Mco = McBound - 0.3 + np.arange(9) / 10  # 9 valores

    params = np.zeros((9, 4))  # a, b, mu, sigma
    prob = np.zeros(9)
    savedmodel = np.zeros((9, nbm))

    for i in range(9):
        lower_bound = Mco[i] - mbin / 2
        indmag = np.where(mag > lower_bound)[0]
        nbev = len(indmag)
        if nbev == 0:
            prob[i] = np.nan
            continue

        b = np.log10(np.exp(1)) / (np.mean(mag[indmag]) - lower_bound)
        a = np.log10(nbev) + b * Mco[i]
        cumN = 10 ** (a - b * FMD['m'])
        params[i, 0] = a
        params[i, 1] = b

        # No acumulado teórico
        cumNtmp = np.append(cumN, 10 ** (a - b * (max(FMD['m']) + mbin)))
        N = np.abs(np.diff(cumNtmp))

        m_vals = FMD['m']
        Nd = FMD['noncum']
        indLow = np.where(m_vals < Mco[i])[0]
        indHigh = np.where(m_vals >= Mco[i])[0]

        # Normalización para el ajuste
        if len(indLow) == 0 or len(indHigh) == 0:
            prob[i] = np.nan
            continue

        mLow = m_vals[indLow]
        NLow = N[indLow]
        NdLow = Nd[indLow]

        # Eliminar ceros
        maskLow = NdLow != 0
        if not np.any(maskLow):
            prob[i] = np.nan
            continue

        mLow_fit = mLow[maskLow]
        NdLow_fit = NdLow[maskLow] / max(NdLow[maskLow])
        mLow_fit_shifted = mLow_fit - min(mLow_fit)

        # Ajuste no lineal: Nd ~ NORMCDF
        #q(M∣μ,σ) 
        try:
            popt, _ = curve_fit(
                lambda x, mean, sd: norm.cdf(x, loc=mean, scale=sd),
                mLow_fit_shifted,
                NdLow_fit,
                p0=[mu, sig],
                maxfev=10000
            )
            fit_mu, fit_sigma = popt
        except RuntimeError:
            prob[i] = np.nan
            continue

        params[i, 2] = fit_mu
        params[i, 3] = fit_sigma

        # Predicción con la normal ajustada
        #Se combinar ambos modelos y se calcula una verosimilitud logarítmica (basada en Poisson) entre los datos observados y el modelo completo.
        fitted_N = norm.cdf(mLow_fit_shifted, loc=fit_mu, scale=fit_sigma) * max(NdLow[maskLow])
        mLow_full = mLow_fit
        NdLow_full = NdLow[maskLow]

        # Restaurar magnitudes originales
        mLow_full += min(mLow_fit)

        # Modelo final
        m_combined = np.concatenate([mLow_full, m_vals[indHigh]])
        N_combined = np.round(np.concatenate([fitted_N, N[indHigh]]))
        Nd_combined = np.concatenate([NdLow_full, Nd[indHigh]])

        model_full = np.zeros(nbm)
        indices_combined = np.concatenate([indLow[maskLow], indHigh])
        model_full[indices_combined] = N_combined
        savedmodel[i, :] = model_full

        # Probabilidad logarítmica (log base 10 de Poisson)
        probtmp = np.zeros(nbm)
        check = model_full > 0
        Pmodel = model_full[check]
        Pdata = Nd[check]
        #se calcula una verosimilitud logarítmica (basadaen Poisson) 
        # entre los datos observados y el modelo completo.
        probtmp[check] = (1 / np.log(10)) * (-Pmodel + Pdata * np.log(Pmodel) - gammaln(Pdata + 1))
        prob[i] = -np.sum(probtmp)

    # Selección del mejor Mc
    if np.all(np.isnan(prob)):
        return None  # no se pudo ajustar

    indbestfit = np.nanargmin(prob)
    return {
        'Mc': Mco[indbestfit],
        'a': params[indbestfit, 0],
        'b': params[indbestfit, 1],
        'mu': params[indbestfit, 2],
        'sigma': params[indbestfit, 3],
        'model': savedmodel[indbestfit, :],
        'Mco': Mco,
        'prob': prob
    }


import numpy as np
from scipy.stats import mannwhitneyu
import matplotlib.pyplot as plt

def fmbass(a, delta=0.1, plot=True, alldisc=False):
    """
    Estimate magnitude of completeness (m0) using the Maximum Curvature Method (FMD analysis).
    #https://www.seismosoc.org/Publications/BSSA_html/bssa_97-5/06181-esupp/

    Parameters:
    -----------
    a : array-like
        Magnitude observations.
    delta : float, optional
        Bin width for histogram (default: 0.1).
    plot : bool, optional
        If True, produce a log-scale plot of the frequency-magnitude distribution.
    alldisc : bool, optional
        If True, return all detected discontinuities (tau, p-values) and m0 twice.

    Returns:
    --------
    m0 : list of float
        Two estimates of the magnitude of completeness (first two by p-value).
    OR, if alldisc:
    disc : dict
        {'discmag': discontinuity magnitudes,
         'p': p-values,
         'm0': m0 estimates}
    """
    a = np.asarray(a)
    # Remove NaNs
    a = a[~np.isnan(a)]
    if a.size == 0:
        raise ValueError("Input array 'a' is empty or all NaN.")

    # Histogram binning
    minmag = a.min()
    maxmag = a.max()
    if maxmag <= minmag:
        raise ValueError(f"All magnitudes are equal (={minmag}); cannot bin data.")
    # Define breaks from (min-delta/2) to (max+delta/2)
    breaks = np.arange(minmag - delta/2, maxmag + delta/2 + delta/1e-6, delta)
    counts, _ = np.histogram(a, bins=breaks)
    n = counts.size
    if n < 2:
        raise ValueError(f"Not enough bins ({n}) for delta={delta}. Try different delta or more data.")

    # Bin centers
    bin_centers = breaks[:-1] + delta/2

    # Complementary cumulative counts (excluding last bin)
    cum_counts = np.cumsum(counts)
    rem_counts = len(a) - cum_counts[:-1]
    # Filter out zero or negative residual counts
    mask_nc = rem_counts > 0
    if not np.any(mask_nc):
        raise ValueError("No remaining events for cumulative counts; check delta or data range.")
    log_nc = np.log10(rem_counts[mask_nc])
    xc = bin_centers[:-1][mask_nc]

    # Non-cumulative counts
    log_n = np.log10(counts, where=(counts>0), out=np.full_like(counts, -np.inf, dtype=float))
    mask_n = np.isfinite(log_n)
    x = bin_centers[mask_n]
    log_n = log_n[mask_n]

    # Segment slopes
    if len(x) < 3:
        raise ValueError("Not enough non-zero bins for slope calculation.")
    sl = np.diff(log_n) / np.diff(x)
    xsl = x[1:]

    # Plotting
    if plot:
        try:
            plt.figure()
            plt.scatter(xc, 10**log_nc, label='Cum. Events', marker='o')
            plt.scatter(x, 10**log_n, label='Bin Events', marker='x')
            plt.yscale('log')
            plt.xlabel('Magnitude')
            plt.ylabel('Number of events')
            plt.legend()
            plt.show()
        except ValueError as ve:
            raise ValueError(f"Plotting error: {ve}. Sizes: xc={xc.size}, log_nc={log_nc.size}")

    # Iterative discontinuity detection
    niter = 3
    N = sl.size
    tau = []
    pva = []
    sl_work = sl.copy()

    for j in range(niter):
        # Rank-based detection statistic
        ranks = np.argsort(np.argsort(sl_work)) + 1
        SA = np.abs([2 * ranks[:i].sum() - i * (N + 1) for i in range(1, N+1)])
        n1 = np.argmax(SA) + 1  # 1-based index for split
        if 2 < n1 <= (N - 2):
            #Wilcoxon rank sum test
            stat = mannwhitneyu(sl_work[:n1], sl_work[n1:], alternative='two-sided', method='asymptotic')
            p = stat.pvalue
            if p < 0.05:
                tau.append(n1)
                pva.append(p)
                # Center segments
                med1 = np.median(sl_work[:n1])
                med2 = np.median(sl_work[n1:])
                sl_work[:n1] -= med1
                sl_work[n1:] -= med2

    if len(pva) == 0:
        raise RuntimeError("No significant discontinuities found; try adjusting delta or data.")

    # Order by p-value and select first two discontinuities
    ip = np.argsort(pva)
    m0 = [round(xsl[tau[i]-1], 6) for i in ip[:2]]

    if alldisc:
        disc = {
            'discmag': [round(xsl[t-1], 6) for t in tau],
            'p': [round(pval, 6) for pval in pva],
            'm0': m0
        }
        return disc
    return m0


def mbass(a, delta=0.1, plot=True, alldisc=False, bs=0):
    """
    Wrapper for fmbass. If bs>0, perform bootstrap replicates.

    Parameters:
    -----------
    a : array-like
        Magnitude observations.
    delta : float, optional
        Bin width (default 0.1).
    plot : bool, optional
        Plot flag for fmbass (ignored if bs>0).
    alldisc : bool, optional
        Pass-through to fmbass.
    bs : int, optional
        Number of bootstrap replicates. If 0, returns a single fmbass output.

    Returns:
    --------
    If bs==0:
        Same as fmbass(a, delta, plot, alldisc)
    else:
        List of bootstrap replicate outputs (each a list or dict matching fmbass output).
    """
    a = np.asarray(a)
    if bs <= 0:
        return fmbass(a, delta=delta, plot=plot, alldisc=alldisc)

    # Bootstrap replicates
    results = []
    n = a.size
    if n == 0:
        raise ValueError("Input array 'a' is empty or all NaN; cannot bootstrap.")
    for _ in range(bs):
        sample = np.random.choice(a, size=n, replace=True)
        results.append(fmbass(sample, delta=delta, plot=False, alldisc=alldisc))
    return results
