import { defineConfig } from 'vite';
import { resolve } from 'path';

export default defineConfig({
  base: './',
  build: {
    rollupOptions: {
      input: {
        main: resolve(__dirname, 'index.html'),
        simulations: resolve(__dirname, 'simulation/index.html'),
        sphFluid: resolve(__dirname, 'simulation/sph-fluid/index.html'),
        cloth: resolve(__dirname, 'simulation/cloth/index.html'),
      },
    },
  },
});
