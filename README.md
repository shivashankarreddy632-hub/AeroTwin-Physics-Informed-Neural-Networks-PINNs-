1. Project Overview

AeroTwin is a data-driven digital twin project that aims to combine experimental fluid-flow measurements, thermal data analysis, machine learning, and Physics-Informed Neural Networks (PINNs).

The project focuses on understanding the relationship between fluid flow and heat transfer using experimental datasets. It aims to develop computational models that can predict thermal behavior and flow characteristics while incorporating physical laws into the learning process.

The initial implementation uses experimental data from a three-hole film-cooling configuration, including Particle Image Velocimetry (PIV), Infrared (IR) thermography, and anemometry measurements under different blowing ratios.

The long-term objective is to extend this framework toward advanced thermal analysis and digital twin applications for turbine cooling systems.

2. Project Objectives

Analyze experimental fluid-flow and thermal datasets.

Clean and preprocess large scientific datasets.

Visualize three-dimensional flow fields and thermal distributions.

Develop machine learning models for temperature and cooling-effectiveness prediction.

Investigate Physics-Informed Neural Networks for incorporating governing physical equations.

Develop a REST API for model execution and data access.

Build an interactive web dashboard for visualization and prediction.

Establish a foundation for future turbine cooling digital twin applications.

3. Problem Statement

Thermal management is an important challenge in gas turbines and other high-temperature engineering systems.

Film cooling is commonly used to protect hot surfaces by introducing cooler air through holes in the surface. The injected air forms a protective cooling layer and changes the local velocity, turbulence, and temperature distributions.

Understanding this behavior requires analyzing several types of experimental measurements.

Traditional machine learning models can learn patterns from experimental observations, but they do not automatically enforce physical laws.

Physics-Informed Neural Networks provide an approach for combining measurement data with governing differential equations during model training.

AeroTwin aims to investigate this combination to improve the analysis and prediction of fluid-flow and thermal behavior.

4. Experimental Dataset Description

The project currently uses three experimental data modalities.

4.1 Particle Image Velocimetry (PIV)

PIV data provides information about the fluid velocity field and turbulence characteristics.

Dataset characteristics:

Two experimental conditions: BR=1 and BR=2.

3D structured measurement grid.

252,000 measurement points per condition.

22 variables.

Important variables include:

X/D, Y/D, Z/D – normalized spatial coordinates.

U/Uinf – normalized streamwise velocity.

V/Uinf – normalized vertical velocity.

W/Uinf – normalized spanwise velocity.

Velocity/Uinf – normalized velocity magnitude.

Vorticity – flow rotation characteristics.

Reynolds stresses – turbulent momentum transport.

Turbulence-related variables.

Temperature-related measurements.

4.2 Infrared Thermography (IR)

IR data provides surface temperature and film-cooling effectiveness measurements.

Dataset characteristics:

Two experimental conditions: BR=1 and BR=2.

307,200 measurement points per condition.

Four variables.

Important variables:

T_IR – infrared surface temperature.

eta_IR – infrared film-cooling effectiveness.

x/D – normalized streamwise coordinate.

y/D – normalized transverse coordinate.

This dataset is used for thermal visualization and temperature/cooling-effectiveness prediction.

The Tecplot files are used as the canonical input for the initial cleaning pipeline. The Excel files are alternate exports of the IR measurements and are not imported alongside the same .dat files to avoid duplicate observations.

4.3 Anemometry Data

Anemometry data provides additional point-based and cross-sectional measurements of flow and thermal characteristics.

Dataset characteristics:

Centerline measurements for BR=1 and BR=2.

X-plane measurements for BR=1 and BR=2.

Four experimental files.

Centerline files contain 24 variables.

X-plane files contain 23 variables.

Important variables include:

Tu_2wire – turbulence-related measurement.

Pt – total pressure.

Ps – static pressure.

rho – density.

x/D, y/D, z/D – normalized coordinates.

u/Uinf – normalized velocity.

Velocity fluctuation measurements.

Temperature fluctuation measurements.

Turbulent heat flux.

Reynolds stresses.

Integral length scales.