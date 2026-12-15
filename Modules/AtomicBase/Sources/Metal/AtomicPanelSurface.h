#pragma once
#include <metal_stdlib>
using namespace metal;

// Shared material evaluation. The raster adapter supplies screen derivatives and a mipmapped
// sampler. At a traced hit the adapter supplies differences on the triangle and atlas samples.
// All derivatives must use the same pair of directions, in world metres.
struct AtomicPanelPoint {
    float3 part;
    float3 panel;
    float seed;
};
struct AtomicPanelFrame {
    float3 normal, view;
    float pixel;
    float3 dx, dy;
    float3 partX, partY;
    float2 panelX, panelY;
};
struct AtomicPanelFinish {
    float3 baseColor;
    float3 normal;
    float roughness, specular, ambientOcclusion;
    float clearcoat, clearcoatRoughness;
};

// Four columns, two rows. RGB stores tangent normal XY and height (-14 ... +6 mm).
template<typename Maps>
static inline float3 linen_sample(Maps maps, float2 tile, float2 uv, float lod) {
    float border = exp2(lod) / 256.;
    uv.y = 1. - uv.y;
    float2 coord = (tile + clamp(uv, border, 1.-border)) * float2(.25, .5);
    return maps.fold(coord,lod);
}

template<typename Maps>
static inline AtomicPanelFinish atomic_woven_panel(AtomicPanelPoint point, AtomicPanelFrame frame,
                                                   float4 control, Maps maps) {
    float3 n = frame.normal, v = frame.view, p = point.part;
    float pixel = frame.pixel;
    float2 uv = point.panel.xy, du = frame.panelX, dv = frame.panelY;
    float3 dx = frame.dx, dy = frame.dy;
    float3 t = cross(dy,n), b = cross(n,dx);
    float det = dot(dx,t);
    float3 gradU = (du.x*t + dv.x*b)*sign(det)/max(abs(det),1.e-14);
    float3 gradV = (du.y*t + dv.y*b)*sign(det)/max(abs(det),1.e-14);
    int index = int(round(10.*point.panel.z))-1;
    bool clay = index == 7;
    bool pillow = index == 3 || clay;
    float3 dye = control.rgb;
    if (clay) dye *= float3(3.02,.847,.698);
    // The original oatmeal swatch spans 96 threads. Moss and clay have coarser yarn.
    float pitch = pillow ? (clay ? .0016 : .0019) : .00142;
    float3 px = frame.partX, py = frame.partY;
    float3 shift = 0.;
    if (uv.x < 0.) dye *= .72;
    float occlusion = 1.;
    float edge = min(min(uv.x,1.-uv.x),min(uv.y,1.-uv.y));
    float lod = clamp(log2(max(length(du),length(dv))*256.+.00001),0.,5.);
    float fade = smoothstep(0.,.04,edge) * (1.-smoothstep(3.,5.,lod));
    if (index >= 0 && index < 8 && fade > 0.) {
        float2 tile = float2(index%4,index/4);
        float2 view = float2(dot(v,gradU), dot(v,gradV))/max(.38,dot(n,v));
        // A distant panel takes only one filtered normal sample. Near a fold,
        // interpolate the first crossing of the height field along the view ray.
        float amount = (1.-smoothstep(.0012,.004,pixel))*fade*control.w;
        float2 st = uv;
        if (amount > .01) {
            float prev = 1.;
            for (int i=0; i<=8; ++i) {
                float depth = float(i)*.125;
                float z = .006-.020*depth;
                float h = linen_sample(maps,tile,uv+view*(amount*z),lod).b;
                float gap = 1.-depth-h;
                if (gap <= 0.) {
                    float f = -gap / max(prev-gap,.00001);
                    st += view * amount * (z+.0025*f);
                    break;
                }
                prev = gap;
            }
        }
        // Move the weave and the fold together, including on an oblique view.
        float area = du.x*dv.y-du.y*dv.x;
        float2 delta = (st-uv) * (sign(area)/max(abs(area),1.e-12));
        shift = px*dot(delta,float2(dv.y,-dv.x)) + py*dot(delta,float2(-du.y,du.x));
        float3 packed = linen_sample(maps,tile,st,lod);
        float2 xy = (packed.xy*2.-1.) * (pillow ? .85 : .73);
        float3 normal = gradU*(xy.x/max(length(gradU),.001)) + gradV*(xy.y/max(length(gradV),.001));
        n = normalize(n + normal*fade/max(.48,sqrt(saturate(1.-dot(xy,xy)))));
        occlusion -= fade * saturate(.70-packed.b)*.67;
    }
    float scale = 1./(96.*pitch);
    // Blend in part space on rounded returns, keeping the yarn at the same scale on every face.
    float3 axis = cross(px,py);
    float3 weights = dot(axis,axis) > 1.e-28 ? normalize(axis) : float3(0.,0.,1.);
    weights *= weights;
    weights *= weights;
    weights /= weights.x+weights.y+weights.z;
    float3 q = (p+shift)*scale;
    float3 a = maps.yarn(q.yz,px.yz*scale,py.yz*scale);
    float3 c = maps.yarn(q.zx,px.zx*scale,py.zx*scale);
    float3 e = maps.yarn(q.xy,px.xy*scale,py.xy*scale);
    float luminance = dot(weights,float3(a.b,c.b,e.b))*2.;
    float3 slopes = float3(0.,a.rg-.5)*weights.x + float3(c.g-.5,0.,c.r-.5)*weights.y
                  + float3(e.rg-.5,0.)*weights.z;
    float3 detail = (t*dot(slopes,px) + b*dot(slopes,py)) * sign(det)/max(abs(det),1.e-14);
    // Keep steep fold normals inside the visible hemisphere on grazing views.
    float rim = powr(saturate(1.-dot(v,frame.normal)),3.);
    float3 bumped = normalize(n + detail*2.35);
    float facing = dot(bumped,v);
    float gap = .09 - facing;
    bumped += v * (.5 * (gap + sqrt(gap*gap+.0064)));
    float sheen = pillow ? (clay ? .17 : .14) : .28;
    AtomicPanelFinish s = {};
    s.baseColor = dye * luminance * occlusion + float3(.68*sheen*rim + (pillow ? .013 : 0.));
    s.normal = normalize(bumped);
    s.roughness = .82;
    s.specular = .24;
    s.ambientOcclusion = occlusion;
    return s;
}

// Dye and grain are independent. Distances are in metres.
static float3 ct_hash(float3 p) {
    p = fract(p * float3(.1031, .1030, .0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx)*p.zyx);
}

static float ct_noise(float3 p) {
    float3 f = fract(p), q = floor(p);
    f = f*f*(3.0-2.0*f);
    float4 corners = float4(ct_hash(q).x,ct_hash(q+float3(0,1,0)).x,
                            ct_hash(q+float3(0,0,1)).x,ct_hash(q+float3(0,1,1)).x);
    q.x += 1;
    float4 other = float4(ct_hash(q).x,ct_hash(q+float3(0,1,0)).x,
                          ct_hash(q+float3(0,0,1)).x,ct_hash(q+float3(0,1,1)).x);
    float4 h = mix(corners,other,f.x);
    float2 yz = mix(h.xz,h.yw,f.y);
    return mix(yz.x,yz.y,f.z);
}

static float ct_cloud(float3 p) {
    return .53*ct_noise(p)+.265*ct_noise(p*2.03+9.7)+.135*ct_noise(p*4.07)+.07*ct_noise(p*8.17);
}

// Distance to the two closest pores approximates a Voronoi edge.
static float ct_grain(float3 p) {
    float a=4,b=4;
    for(int i=-1;i<=1;i++) for(int j=-1;j<=1;j++) for(int k=-1;k<=1;k++) {
        float3 c=float3(i,j,k);
        float3 r=c+ct_hash(floor(p)+c)-fract(p);
        float d=dot(r,r);
        b=min(b,max(d,a));
        a=min(a,d);
    }
    return (sqrt(b)-sqrt(a))*.5;
}

struct AtomicHideRelief {
    float height, crease;
};

static inline AtomicHideRelief atomic_hide_relief(AtomicPanelPoint point, float pixel) {
    float3 p = point.part;
    float panel = point.panel.b;
    bool deck = panel > .275 && panel < .575;
    bool button = abs(panel - .6) < .02;
    bool seat = panel > .65 && panel < .95;
    float crease = button ? .94 : 1.;
    float detail = 1 - smoothstep(.0003, .00125, pixel);
    float grain = 0;
    if (detail > .001) grain = .44 * ct_grain(p * 670) + ct_noise(p * 1180);
    float h = (detail * grain + .95 * ct_cloud(p * 196) * (1 - smoothstep(.001, .004, pixel))) * .0000882;

    if (panel < .575) {
        float mask = saturate((panel - (deck ? .3 : 0.)) * 4.);
        float2 uv = (point.panel.rg - .5) * float2(48., 12.);
        // v = 0 is the last button row. Above it the pleats run out over the roll.
        float x = uv.x, y = deck ? uv.y : min(0., uv.y) + .07 * (1 - exp(-max(uv.y, 0.) * 12.));
        float a=x+y,b=x-y;
        float sa=sin(M_PI_F*a), sb=sin(M_PI_F*b);
        a+=.023*sin(2*M_PI_F*b+1.6*sin(a*2.35))*sb*sb;
        b+=.025*sin(2*M_PI_F*a+1.7*sin(b*1.35))*sa*sa;
        float2 d=fract(float2(a,b)+.5)-.5;
        float pinch=exp(-dot(d,d)*23.);
        float2 widths=.020+.014*exp(-d.yx*d.yx*24.);
        float2 g=d/widths;
        float2 seam=exp(-g*g);
        float2 lip=exp(-powr(abs((d-1.6*widths)/.036),float2(2.)));
        float roll=deck ? 0. : smoothstep(0.,.44,uv.y);
        float tail=fract(x+.5+.013*sin(7*x+uv.y*5.))-.5;
        float gather=exp(-tail*tail*490.);
        float folds=sin(d.x*86+d.y*43+sin(d.y*38+1.4*a)+b*2.7)+.4*sin(d.y*66-d.x*25+2.7*a+cos(d.y*17));
        float pleat=mix(-.00135*(seam.x+seam.y)+.00060*(lip.x+lip.y)+.00082*pinch*folds,
                                        -.0042*gather+.00042*sin(50*x+uv.y*8.)*gather,roll);
        h += mask * pleat;
        float cavity = mix((1 - .52 * max(seam.x, seam.y)) * (1 - .32 * pinch), 1 - .26 * gather, roll);
        crease *= mix(1., cavity, mask);
    } else if (seat) {
        float2 st = point.panel.rg * 2. - 1.;
        float depth = panel - .7;
        float angle = atan2(st.y, st.x + .0001);
        float seed = point.seed * 6.;
        float bend=angle+.029*sin(angle*14+3*seed)+.012*cos(7*angle+seed+34*depth);
        float ripple=sin(92*bend+26*depth+2*seed)+.6*cos(133*bend-23*depth+seed)+.45*cos(197*bend+6*seed);
        float cr=.00082*ripple*exp(-powr(abs((depth-.026)/.023),2.))*(.09+1.3*powr(abs(st.x*st.y),4.)+.24*powr(abs(sin(8*angle+3*seed)),6.));
        h+=(cr+.0024*cos(15*p.x+seed*2)*sin(11*p.z+3*seed));
    }
    return {h, crease};
}

static inline AtomicPanelFinish atomic_tufted_panel(AtomicPanelPoint point, float3 dye, float3 n,
                                                    float crease, float3 slope) {
    float3 p = point.part;
    float panel = point.panel.z;
    bool deck = panel > .275 && panel < .575;
    bool button = abs(panel - .6) < .02;
    bool seat = panel > .65 && panel < .95;
    float stain = .5 + .51 * (.64 * ct_cloud(p * 6) + .36 * ct_cloud(p * 66) - .5);
    float3 leather = dye * mix(float3(.375, .2353, .2857), float3(1.625, 1.7647, 1.7143),
                                             saturate((stain - .225) / .55));

    AtomicPanelFinish s = {};
    s.baseColor=leather*float3(1.04,1.14,1.16)*powr(crease,1.52);
    if (deck) s.baseColor*=float3(1.05,1.20,1.32);
    if (button) s.baseColor*=1.32;
    if (seat) s.baseColor*=1.07;
    s.normal=normalize(n-slope*min(1.0,.48/max(length(slope),.0001)));
    // Atomic expects the GGX alpha, the square of perceptual roughness.
    float r = clamp(.305 + .218 * ct_cloud(p * 103) + .12 * (1 - crease), .26, .74);
    s.roughness = r * r;
    s.clearcoat=.12;
    s.clearcoatRoughness=.1024;
    float scale = deck ? .135 : (seat ? .72 : (button ? .35 : .55));
    s.specular=scale*clamp(crease*1.20,.12,1.);
    s.ambientOcclusion=clamp(crease,.48,1.);
    return s;
}
