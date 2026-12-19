#version 330
flat in vec3 ink;
out vec4 count;
void main(){count=vec4(ink*(gl_FrontFacing?1.0:-1.0),0.0);}
