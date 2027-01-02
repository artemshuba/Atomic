# Third-party notices

Atomic has no package dependencies. It includes the following third-party data.

## Area light tables

Rectangular area lights in the rasterizer are shaded with Linearly Transformed Cosines. The method needs two small precomputed tables, `ltc_matrix.f32` and `ltc_magnitude.f32` in `Modules/AtomicBase/Sources/Metal/Resources`. They are derived from the GGX fit in [selfshadow/ltc_code](https://github.com/selfshadow/ltc_code), described in:

> Real-Time Polygonal-Light Shading with Linearly Transformed Cosines.
> Eric Heitz, Jonathan Dupuy, Stephen Hill and David Neubelt.
> ACM Transactions on Graphics (Proceedings of ACM SIGGRAPH 2016) 35(4), 2016.
> Project page: https://eheitzresearch.wordpress.com/415-2/

```text
Copyright (c) 2017, Eric Heitz, Jonathan Dupuy, Stephen Hill and David Neubelt.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* If you use (or adapt) the source code in your own work, please include a 
  reference to the paper:

  Real-Time Polygonal-Light Shading with Linearly Transformed Cosines.
  Eric Heitz, Jonathan Dupuy, Stephen Hill and David Neubelt.
  ACM Transactions on Graphics (Proceedings of ACM SIGGRAPH 2016) 35(4), 2016.
  Project page: https://eheitzresearch.wordpress.com/415-2/

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

```

## Quake screenshot

`docs/images/quake.webp` shows levels, models and textures from Quake, copyright id Software. The Apache License of this repository does not cover them. No game files are included.

## Silent Hill screenshot

`docs/images/shr.jpg` shows levels, models and textures from Silent Hill, copyright Konami. The Apache License of this repository does not cover them. No game files are included.
