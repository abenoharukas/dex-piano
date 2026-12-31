#coding:850
from numpy import*
c,a,p,r=split((array([*"}vŒnˆdOØJ*øK*â]E‹#v©´•“Œ‘£§²¦¶•™˜jwj‡Šø5ÖÖ{Öåå‹åÔÔzÔ÷÷÷÷eUvST9zÓq]~Ğt`ƒÕxg{}…".encode('850')])-143)*.015,4)
def step(t,q,A,B,S=[0]*6):
 m,T,z,w,b,h=S;(l,R),(y,Y)=sort([A[:2],B[:2]],0).T;d=A[0]-B[0]+1j*(A[1]-B[1])
 if t==0:m=T=z=w=b=0;h=q
 v=abs(d)>.018;w+=v*z and angle(d/z);z=d*v
 if m:
  g,k=r,1.12
  if(l<-.012)&(R<.015)|(t-T>1.55):m,T,b=0,t,w
 else:
  u=t-T-.4+.75*(T>0);g=h+clip(u/.35,0,1)*(c+a*sin(3.18*u+p)-h);k=.03
  if(w-b>2.7)&(y>.048)&(Y-y<.016)&(R>.021):m,T=1,t
 S[:]=m,T,z,w,b,h;return g+k*(g-q)