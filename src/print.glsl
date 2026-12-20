// Library code below is bundled from shader-skills (MIT): https://github.com/gokayfem/shader-skills
// ---- shader-skills library: color ----
// Exact sRGB decode (EOTF): encoded [0,1] -> linear.
vec3 srgbToLinear(vec3 c) {
    c = max(c, 0.0);
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c));
}
// Exact sRGB encode (OETF): linear -> display [0,1]. Apply exactly once, after tonemapping. pow(c, 1/2.2) is visibly wrong near black (0.001 encodes to 0.013 here vs 0.043 with 2.2).
vec3 linearToSrgb(vec3 c) {
    c = max(c, 0.0);
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}
// Relative luminance of linear Rec.709 / sRGB color.
float luminance(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

// ---- shader ----
// Noise and cloud functions from GLSL Studies, print/lib/04_letterpress_impression_with_ink_squeeze.glsl (MIT)
float hash2(vec2 cell) {
    uvec2 v = uvec2(ivec2(floor(cell)));
    uint n = (v.x * 1597334677u) ^ (v.y * 3812015801u);
    n = (n ^ (n >> 16u)) * 2246822519u;
    return float(n ^ (n >> 13u)) / 4294967296.;
}

float fiberNoise(vec2 p) {
    vec2 cell = floor(p), f = fract(p);
    f = f*f*(3.-2.*f);
    return mix(mix(hash2(cell),hash2(cell+vec2(1,0)),f.x),
               mix(hash2(cell+vec2(0,1)),hash2(cell+1.),f.x), f.y);
}

float cloud(vec2 p) {
    return .52*fiberNoise(p)+.27*fiberNoise(p*2.13+5.)+.14*fiberNoise(p*4.37-9.)+.07*fiberNoise(p*9.17);
}

// IMPRINT | frame in -> surface-registered pigment out
// iChannel0 = RGB Muse frame, iChannel1 = mipmapped GPU die
// iChannel2 = first-frame normals / depth, plus 120 calibrated poses in left gutter
// iChannel3 = SAM mask. All images use a top-down texture convention.
// DEBUG_MODE 1 die, 2 normals, 3 relative depth, 4 silhouette, 5 shading, 6 grid
#ifndef DEBUG_MODE
#define DEBUG_MODE 0
#endif
const float INK_DENSITY=1.0;
const float PAPER_TOOTH=0.19;
const float SPECULAR_GAIN=0.94;
const float WRAP=1.0;
const float SPIN_GAIN=1.0;

vec4 meta(int col,int frame){
    return texelFetch(iChannel2,ivec2(col,frame),0);
}
mat3 pose(int frame){
    return mat3(meta(0,frame).xyz,meta(1,frame).xyz,meta(2,frame).xyz);
}
vec2 projectPoint(mat3 m,vec2 p){
    vec3 x=m*vec3(p,1.0);
    return x.xy/max(x.z,0.00001);
}
// Catmull-Rom upsampling. Fuse the inner pair of weights using bilinear hardware.
void kernel(float x,float scale,out vec3 positions,out vec3 weights){
    float q=x*scale-.5;
    float t=fract(q);
    float a=t*(-.5+t*(1.0-.5*t));
    float b=1.0+t*t*(-2.5+1.5*t);
    float c=t*(.5+t*(2.0-1.5*t));
    float d=.5*t*t*(t-1.0);
    weights=vec3(a,b+c,d);
    positions=(floor(q)+.5+vec3(-1.0,c/(b+c),2.0))/scale;
}
vec3 plate(vec2 uv){
    vec2 res=vec2(textureSize(iChannel0,0));
    vec3 x,y,wx,wy;
    kernel(uv.x,res.x,x,wx);
    kernel(uv.y,res.y,y,wy);
    vec3 col=vec3(0.0);
    for(int k=0;k<3;k++){
        for(int j=0;j<3;j++){
            col+=textureLod(iChannel0,vec2(x[k],y[j]),0.0).rgb*wx[k]*wy[j];
        }
    }
    return clamp(col,0.0,1.0);
}
// Filter four subpixel footprints in label space. Overlap them slightly so
// a fine stroke crossing a pixel boundary stays visible throughout the move.
vec4 samplePrint(vec2 p){
    vec2 x=dFdx(p), y=dFdy(p);
    // Include the plate's optical footprint even on enlarged close-ups.
    vec2 scale=iResolution.xy/vec2(textureSize(iChannel0,0));
    vec2 width=sqrt(vec2(.36)+.034*scale*scale);
    vec2 dx=width.x*x, dy=width.y*y;
    vec2 a=.5*(dx+dy), b=.5*(dx-dy);
    return .25*(textureGrad(iChannel1,p+a,dx,dy)+textureGrad(iChannel1,p-a,dx,dy)
               +textureGrad(iChannel1,p+b,dx,dy)+textureGrad(iChannel1,p-b,dx,dy));
}
// Unroll only the ink. Always sample the original die.
vec2 surface(vec2 p,int id,float spin){
    float x=2.0*p.x-1.0;
    if(id==1||id==4){
        int n=clamp(iFrame,0,119);
        // Profiles are measured independently. x,y = transverse slopes and z,w = sagittae.
        vec4 bends=meta(3,n);
        vec3 rails=meta(4,n).xyz;
        float radius=(id==1)?1.0:mix(1.16,.87,p.y);
        float a=asin(clamp(x/radius,-.9999,.9999));
        // Invert the rim projection, recovering height on the physical label.
        float sag=1.0-cos(a);
        vec2 shift=(p.x-.5)*bends.xy+bends.zw*sag;
        float z=(p.y-rails.x-shift.x)/max(.001,rails.y+shift.y-rails.x-shift.x);
        p.y=mix(rails.x,rails.y,z);
        float bend=(id==1)?1.0:mix(.12,1.0,smoothstep(.02,.98,p.y));
        float localSpin=spin+rails.z*(p.y-.5);
        p.x=.5+.5*(mix(x,a*radius,bend*WRAP)-localSpin);
    }
    return p;
}
// Matched surface features address the same artwork throughout the shot.
// The coefficients are in normalized die coordinates, after unrolling.
vec2 materialPoint(vec2 p,int n){
    vec4 a=meta(5,n), b=meta(6,n), c=meta(7,n);
    vec2 t=clamp(2.*p-1.,-1.,1.);
    vec2 slip=a.xy+a.zw*t.x+b.xy*t.y+b.zw*t.x*t.y
             +c.xy*t.x*t.x+c.zw*t.y*t.y;
    return p-slip;
}
void mainImage(out vec4 fragColor,in vec2 fragCoord){
    vec2 uv=fragCoord/iResolution.xy;
    int n=clamp(iFrame,0,119);
    int id=int(meta(1,n).w+.5);
    float spin=meta(0,n).w*SPIN_GAIN;
    vec3 base=plate(uv);
    vec2 q=projectPoint(pose(n),uv);
    vec2 p=surface(q,id,spin);
    if(id!=6) p=materialPoint(p,n);
    vec2 st=projectPoint(inverse(pose(0)),q);
    vec4 field=textureLod(iChannel2,clamp(st,.01,.99),0.0);
    vec3 normal=normalize(vec3(1.0-2.0*field.rg,max(.1,field.b*2.0-1.0)));
    float bias=field.a-meta(2,n).w;
    float incidence=clamp(.53+.47*normal.z-.29*normal.x+.12*normal.y-.45*bias,.46,1.19);
    float mask=textureLod(iChannel3,uv,0.0).r;
    float footprint=step(max(abs(q.x-.5),abs(q.y-.5)),.5);
    // Gradient filtering is evaluated before branching so strokes antialias on curved edges.
    vec4 art=samplePrint(p);
    vec3 ink=art.rgb;
    float alpha=(id==6 ? art.a : max(ink.r,ink.g))*mask*footprint;
    vec2 offset=1.0/vec2(textureSize(iChannel0,0));
    vec3 blur=textureLod(iChannel0,uv+offset*vec2(-1.4,-1.4),0.0).rgb+
              textureLod(iChannel0,uv+offset*vec2(-1.4, 1.4),0.0).rgb+
              textureLod(iChannel0,uv+offset*vec2( 1.4,-1.4),0.0).rgb+
              textureLod(iChannel0,uv+offset*vec2( 1.4, 1.4),0.0).rgb;
    float detail=luminance(base-.25*blur);
    // Dye density follows the surface, local speculars travel over the print.
    vec3 color=vec3(.1);
    float light=1.0;
    float gloss=0.0;
    float second=ink.g/max(ink.g+ink.r,.0001);
    if(id==1){
        color=mix(vec3(1.0,.983,.857),vec3(1.0,.80,.29),second);
        light=max(.73,(.46+.55*base.r+.24*base.g)*mix(1.0,incidence,.72));
        gloss=.37*smoothstep(.63,.95,base.g);
    }else if(id==2){
        color=mix(vec3(.088,.080,.053),vec3(.435,.291,.088),second);
        light=(.58+.66*base.g)*incidence;
        gloss=.07*smoothstep(.96,1.0,base.b);
    }else if(id==3){
        color=vec3(.095,.104,.11);
        light=(.36+.98*base.r)*incidence;
        gloss=smoothstep(.43,.96,base.g);
    }else if(id==4){
        color=mix(vec3(.96,.991,1.0),vec3(.53,.93,.985),second);
        light=(.48+.76*base.b+.19*base.g)*incidence;
        gloss=.36*smoothstep(.68,.96,base.g);
    }else if(id==6){
        // A user-supplied RGBA PNG. Undo premultiplication only after filtering.
        color=clamp(art.rgb/max(art.a,.0001),0.0,1.0);
        light=clamp((.68+.48*luminance(base))*incidence,.48,1.23);
        gloss=.42*smoothstep(.75,1.,luminance(base));
    }else{
        // Ink squeeze and tooth informed by GLSL Studies, print 04.
        vec2 point=p*vec2(248.0,490.0);
        float grain=cloud(point*.55)-.5;
        float squeeze=4.0*alpha*(1.0-alpha);
        float density=.99+PAPER_TOOTH*grain+.06*squeeze;
        color=exp(-density*mix(vec3(2.04,2.28,2.48),vec3(.25,2.16,2.62),second));
        light=(.21+1.15*base.g)*incidence;
    }
    vec3 pigment=srgbToLinear(color)*max(.12,light+detail*1.95);
    vec3 flash=srgbToLinear(base)*gloss*SPECULAR_GAIN;
    if(id==1||id==4){
        // The wet layer sits over the print. Carry the dark rims and bright
        // glints of condensation continuously across the edge of a stroke.
        pigment*=1.-.38*smoothstep(.015,.115,-detail);
        pigment+=vec3(gloss*.2+.24*smoothstep(.035,.18,detail));
    }
    else pigment=mix(pigment,flash,gloss);
    // Preserve the weight of thin dark strokes when filtering onto a bright background.
    float weight=(id==1||id==4||id==6)?1.0:1.74;
    float coverage=1.0-pow(max(0.0,1.0-clamp(alpha*INK_DENSITY,0.0,1.0)),weight);
    vec3 result=linearToSrgb(mix(srgbToLinear(base),max(pigment,vec3(0.0)),coverage));
#if DEBUG_MODE == 6
    // Visualize the actual inverse projection on a regular pattern in label space.
    vec2 coords=p*vec2(10.0,24.0);
    vec2 aa=max(fwidth(coords),vec2(0.00001));
    vec2 dist=abs(fract(coords+.5)-.5)/aa;
    float wire=1.0-smoothstep(.5,1.6,min(dist.x,dist.y));
    float crossHairs=1.0-smoothstep(3.0,4.0,length(dist));
    float edge=smoothstep(.00,.018,min(p.x,1.-p.x))*smoothstep(.03,.09,min(p.y,1.-p.y));
    float panel=footprint*mask*edge;
    result=base*(.09+.49*mask);
    result=mix(result,vec3(1.,.91,.55),panel*wire*.77);
    result=mix(result,vec3(1.),crossHairs*panel);
#elif DEBUG_MODE == 1
    result=vec3(alpha);
#elif DEBUG_MODE == 2
    result=(normal*.5+.5)*footprint;
#elif DEBUG_MODE == 3
    result=vec3(.48+2.0*bias)*footprint;
#elif DEBUG_MODE == 4
    result=vec3(mask);
#elif DEBUG_MODE == 5
    result=vec3(light*.6,gloss,.5+detail)*footprint;
#endif
    fragColor=vec4(clamp(result,0.0,1.0),1.0);
}
