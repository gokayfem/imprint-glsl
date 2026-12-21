// Alternate Imprint pass for an already-printed cylinder.
// Textures: source, projected artwork, tag and panel.
// Reference coordinates use the layout described in docs/repair.md.
uniform vec3 axisPx; // top and lower panel centers, radius
uniform vec4 railsPx; // top, bottom, and their two signed sagittae
uniform vec2 registration[6];
uniform vec4 rules[2];
uniform sampler2D iChannel5; // end lettering coverage
uniform sampler2D iChannel4; // blue paper along the gold rules

float sagitta(float u) {
    return 1. - sqrt(max(1.-u*u, .0001));
}

float window(float x, float lo, float hi, float feather) {
    return smoothstep(lo,lo+feather,x)*(1.-smoothstep(hi-feather,hi,x));
}

vec3 smallPrint(vec2 p, vec3 wrap) {
    // Measure coverage from the pale letters, independent of packshot lighting.
    // Rectify the different amounts of curvature in the two packshot crops.
    float x = (p.x - 1214.) / 85.;
    float y = p.y - (642. - 9.*x - 6.*x*x);
    vec2 tagUV = vec2(96.+196.*x, 110.-14.*x-5.*x*x + 1.91*y) / vec2(342.,204.);
    float ink = texture(iChannel2,tagUV,.42).g;
    float mask = window(x,-.105,1.078,.056)*window(y,-18.5,18.5,3.5);
    vec3 red = mix(vec3(.51,.022,.061),vec3(.40,.013,.035),clamp(x,0.,1.));
    wrap = mix(wrap, mix(red,vec3(.988,.97,.94),clamp((ink-.094)*1.12,0.,1.)),mask);
    float t = (p.x-1050.)/236.;
    float dy = p.y - (741.-6.*t-19.*t*t);
    vec2 panelUV = vec2(131.+495.*t,129.-3.*t-24.*t*t + dy*1.93)/vec2(702.,450.);
    float white = texture(iChannel3,panelUV,.48).r;
    float body = window(t,-.105,1.064,.045)*window(dy,-16.,140.,9.);
    vec3 green = mix(vec3(.118,.405,.244),vec3(.063,.329,.191),clamp(.5*t+.5*t*t,0.,1.));
    return mix(wrap, mix(green,vec3(.887,.898,.862),clamp((white-.015)*1.02,0.,1.)),body);
}

void repairImage(out vec4 fragColor, in vec2 fragCoord){
    vec2 uv=fragCoord/iResolution.xy;
    vec2 size=vec2(textureSize(iChannel0,0));
    vec2 pos=uv*size;
    vec2 extent=vec2(2.*axisPx.z, railsPx.y-railsPx.x);
    vec2 origin=vec2(axisPx.x-axisPx.z, railsPx.x);
    vec2 local=(pos-origin)/extent;
    // Same inverse displacement basis as Imprint's register.solve.
    vec2 k=clamp(2.*local-1.,-1.,1.);
    vec2 slip=registration[0]+registration[1]*k.x+registration[2]*k.y
             +registration[3]*k.x*k.y+registration[4]*k.x*k.x+registration[5]*k.y*k.y;
    pos-=slip*extent;
    float t=clamp((pos.y-railsPx.x)/(railsPx.y-railsPx.x),0.,1.);
    float cx=mix(axisPx.x,axisPx.y,smoothstep(.2,.8,t));
    float u=(pos.x-cx)/axisPx.z;
    vec2 rail=railsPx.xy + railsPx.zw*sagitta(u);
    float v=(pos.y-rail.x)/(rail.y-rail.x);
    // Undo the two measured rim curves and reapply those of the reference.
    float refX=min(1320.,976.+382.*u-24.*pow(max(u,0.),2.));
    float sag=sagitta((refX-960.)/385.);
    float refY=mix(58.+43.*sag,1033.-119.*sag, v);
    vec2 p=vec2(refX,refY);
    vec3 paper=samplePrint(p/vec2(1920.,1080.)).rgb;
    vec3 art=smallPrint(p,paper);
    float coverage=window(u,-.981,.944,.019)*window(v,.003,.988,.013);
    coverage *= 1.-smoothstep(.852,.929,u)*window(v,.13,.555,.06);
    vec3 base=plate(uv);

    float lower=smoothstep(.605,.648,v)*(1.-smoothstep(.926,.981,abs(u)));
    float red=window(u,.478,.955,.044)*window(v,.514,.686,.044);
    float caption=window(u,-.57,.564,.062)*window(v,.517,.639,.020);
    coverage*=max(lower,max(red,caption));

    // Estimate a broad exposure profile. Average across a paper strip so a
    // single video compression block cannot cast a shadow down the label.
    float ix=clamp(u,-.815,.815);
    float illum=0.;
    for(int i=-3;i<=3;i++){
        float dx=ix+float(i)*.025;
        vec2 xy=vec2(axisPx.x+dx*axisPx.z,mix(railsPx.x,railsPx.y,.324));
        vec2 dy=vec2(0.,extent.y*.008);
        vec3 stripe=textureLod(iChannel0,(xy-dy)/size,0.).rgb
                  + textureLod(iChannel0,xy/size,0.).rgb
                  + textureLod(iChannel0,(xy+dy)/size,0.).rgb;
        float ref=luminance(textureLod(iChannel1,vec2(976.+374.*dx,367.)/vec2(1920.,1080.),0.).rgb);
        illum+=luminance(stripe)/(3.*max(.25,ref));
    }
    float gain=clamp(illum/7.,.69,1.22);
    vec3 pigment=art*mix(1.,gain,.78);
    // The original borders stay in camera pixels. Only the letters are
    // sampled in registered label space, fitted between the two gold rules.
    float xCam=(uv.x*size.x-axisPx.x)/axisPx.z;
    vec4 f=vec4(1.,xCam,sagitta(xCam),xCam*sagitta(xCam));
    float top=dot(rules[0],f), bottom=dot(rules[1],f);
    float row=(uv.y*size.y-top)/max(1.,bottom-top);
    float bx=mix(687.,1253.,(u+.744)/1.485);
    float bend=sagitta((bx-965.)/380.);
    float by=80.5+34.*bend+row*(65.5-3.*bend);
    vec3 lettering=samplePrint(vec2(bx,by)/vec2(1920.,1080.)).rgb;
    float ink=clamp((lettering.r-.076)*1.25,0.,1.)*window(bx,682.,1261.,4.);
    vec3 blue=textureLod(iChannel4,vec2(uv.x,.5),0.).rgb;
    vec3 brass=mix(vec3(.96,.842,.267),vec3(.84,.706,.20),smoothstep(.52,.95,abs(u)));
    float mainMask=window(u,-.791,.805,.035)*window(row,.078,.886,.105);
    mainMask*=1.-smoothstep(.744,.82,row)*(1.-smoothstep(.05,.24,abs(u)));
    vec2 first=vec2((u+.945)/.175,(row+.06)/1.12);
    vec2 last=vec2((u-.766)/.203,(row+.062)/1.12);
    vec2 px=dFdx(first)*.86, py=dFdy(first)*.86;
    float leftInk=.25*(texture(iChannel5,first+px,.6).r+texture(iChannel5,first-px,.6).r+
                       texture(iChannel5,first+py,.6).r+texture(iChannel5,first-py,.6).r);
    px=dFdx(last)*.37; py=dFdy(last)*.37;
    float side=.25*(texture(iChannel5,last+px).g+texture(iChannel5,last-px).g+
                     texture(iChannel5,last+py).g+texture(iChannel5,last-py).g);
    float leftMask=window(u,-.966,-.750,.020)*window(row,.075,.930,.105);
    leftMask=max(leftMask,window(u,-.890,-.753,.014)*window(row,-.101,1.144,.070));
    float rightMask=window(u,.750,.986,.020)*window(row,-.099,1.12,.064);
    rightMask=max(rightMask,window(u,.79,.989,.017)*window(row,.151,.834,.115)
                           *(1.-smoothstep(.11,.23,base.r-base.b)));
    // Keep the shoulder and bright side rim visible beyond the end type.
    rightMask*=1.-smoothstep(.963,.982,xCam);
    float area=max(max(leftMask,rightMask),mainMask);
    vec3 band=mix(blue,brass,max(leftInk,ink));
    vec3 sideGold=mix(vec3(.62,.51,.23),vec3(.91,.79,.38),smoothstep(.06,.22,blue.g));
    band=mix(band,sideGold,side);
    if(area>0.) pigment=band;
    coverage=max(coverage,area);
    vec3 result=linearToSrgb(mix(srgbToLinear(base),srgbToLinear(pigment),coverage));
#if DEBUG_MODE == 1
    result=vec3(coverage);
#elif DEBUG_MODE == 5
    result=vec3(.6*gain,10.*abs(slip));
#elif DEBUG_MODE == 6
    vec2 grid=vec2(asin(clamp(u,-.999,.999))*6.,v*14.);
    vec2 dist=abs(fract(grid+.5)-.5)/max(fwidth(grid),vec2(.0001));
    result=mix(base,vec3(.9,1.,.3),coverage*(1.-smoothstep(.5,1.2,min(dist.x,dist.y))));
#endif
    fragColor=vec4(result,1.);
}
