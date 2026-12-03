#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 19 15:07:43 2026

Tools for simulating an amplitude spatial light modulator in 1D
See my Notes:
   Mathematical Model and Sensing Strategy for Off-Axis
   Amplitude-EFC in 1D with Explicit Pupil Function

"""

import numpy as np
import matplotlib.pyplot as plt

setup = {'units': 'microns', 'lambda': 0.8, 'f_eff': 93.75e3, 'Diam':15.e3}
setup['f0'] = 35/setup['Diam']  # spatial freq. of off-axis beam. See notes.
setup['kap0'] = setup['f0']
lamD = setup['lambda']/setup['Diam'] # angle corresponding to lambda/D
flamD = setup['f_eff']*lamD # focal plane distance corresponding to lambda/D
lamf = setup['lambda']*setup['f_eff']
x_scale = 1./setup['Diam']  # spatial frequency scale set by the diameter

def FtRect(x, w, b):
   if w <=0 :
      raise ValueError("Width (w) must be positive.")
   if np.abs(b) + w/2 > setup['Diam']/2:
      raise ValueError("|b| + w/2 is greater than D/2")
   return w*np.sinc(x*w)*np.exp(-1j*2*np.pi*b*x)

#nominal ASF
def ASF_nom(x):
   return FtRect(x, setup['Diam'], 0.)

#The number of terms used in the final sum is 1+2*bigN
#kap - the spatial frequency of the comb
#f0  - the spatial frequency of the off-axis source.  See notes
#   the angle p*lambda/D is p/D
def SincSum(x, w, b, f0=setup['f0'], kap=setup['kap0'], bigN=8, asf=ASF_nom):
   if w < 0. :
      raise ValueError("Width (w) must be non-negative.")
   if np.abs(b) > w/2:
      raise ValueError("|b| <= w/2 .")
   if kap < 0. :
      raise ValueError("comb freq. (kap) must be non-negative.")
   if w*kap >=1 :
      raise ValueError("The product w*kap must be between 0 and 1.")

   sumdex = np.arange(-bigN, bigN+1)
   tot = 0.
   for nn in sumdex:
      tot = tot + w*kap*np.sinc(w*nn*kap)*np.exp(-1j*2*nn*np.pi*b*kap)*asf(x - f0 - nn*kap)
   return tot
