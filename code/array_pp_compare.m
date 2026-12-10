% Random 1-D array: which point process gives low sidelobes?
% Units: wavelengths. N elements on aperture L, broadside beam, pattern vs u = sin(theta).
N = 31; dbar = 1; L = N*dbar; dmin = 0.5; M = 1000;
u = linspace(-1, 1, 16*ceil(2*L)+1)';  ip = (numel(u)+1)/2;   % broadside; main lobe = between first local minima
K = 2*pi*u;

gen = {
  'Poisson (iid uniform)', @() L*rand(N,1)
  'Hard-core (gap>=0.5)',  @() sort(rand(N,1))*(L-(N-1)*dmin) + (0:N-1)'*dmin
  'Jittered lattice',      @() ((0:N-1)' + rand(N,1))*dbar
  'CUE eigenvalues',       @() cue(N)*L
  'Sidon set (distinct d)',@() sidon(N)*L };

nM = size(gen,1); psl = zeros(M,nM); P = zeros(numel(u),nM);
for m = 1:nM
  for t = 1:M
    x  = gen{m,2}();
    pw = abs(sum(exp(1j*K*x.'),2)).^2 / N^2;      % normalised power pattern
    psl(t,m) = psl_db(pw, ip);  P(:,m) = P(:,m) + pw/M;
  end
end

near = abs(u) > 2/L & abs(u) < 0.25;  far = abs(u) >= 0.25;
fprintf('%-24s %8s %8s %10s %10s\n','process','PSL mean','PSL std','near[dB]','far[dB]');
for m = 1:nM
  fprintf('%-24s %8.2f %8.2f %10.2f %10.2f\n', gen{m,1}, mean(psl(:,m)), std(psl(:,m)), ...
          10*log10(mean(P(near,m))), 10*log10(mean(P(far,m))));
end

figure; plot(u, 10*log10(P)); yline(-10*log10(N),'k--'); ylim([-40 0]); grid on
legend(gen(:,1)); xlabel('u'); ylabel('E|AF|^2 / N^2 [dB]'); title('mean pattern');
figure; hold on; for m = 1:nM, histogram(psl(:,m),'DisplayStyle','stairs','Normalization','pdf'); end
legend(gen(:,1)); xlabel('PSL [dB]'); title('peak sidelobe distribution');

function x = cue(N)   % ponytail: eigen-angles live on a circle, we just unroll it to a line
  [Q,R] = qr((randn(N)+1i*randn(N))/sqrt(2));
  Q = Q*diag(diag(R)./abs(diag(R)));               % Haar-unitary fix
  x = (sort(angle(eig(Q))) + pi)/(2*pi);
end

function x = sidon(p)  % p prime. Erdos-Turan set 2pk + (a k^2 mod p): all pairwise differences distinct
  k = (0:p-1)'; a = randi(p-1);                    % ponytail: p must be prime (31 ok)
  x = (2*p*k + mod(a*k.^2,p)) / (2*p^2);
end

function p = psl_db(pw, ip)   % peak sidelobe outside the main lobe (first local minima on both sides)
  iL = ip; while iL > 1 && pw(iL-1) < pw(iL), iL = iL-1; end
  iR = ip; while iR < numel(pw) && pw(iR+1) < pw(iR), iR = iR+1; end
  p = 10*log10(max(pw([1:iL-1, iR+1:end])));
end
